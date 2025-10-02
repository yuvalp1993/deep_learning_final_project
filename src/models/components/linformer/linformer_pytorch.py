import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from src.models.components.flash_genomics_model.flash_genomics_model import Attention
from src.models.components.head import MyModel1


def identity(x, *args, **kwargs):
    return x


def get_act(activation):
    if activation == "gelu":
        return F.gelu
    if activation == "relu":
        return F.relu
    return None


def gen_causal_mask(input_size, dim_k, full_attention=False):
    """Generates a causal mask of size (input_size, dim_k) for linformer Else, it generates
    (input_size, input_size) for full attention."""
    if full_attention:
        return (torch.triu(torch.ones(input_size, input_size)) == 1).transpose(0, 1)
    return (torch.triu(torch.ones(dim_k, input_size)) == 1).transpose(0, 1)


def get_EF(input_size, dim, method="learnable", head_dim=None, bias=True):
    """Retuns the E or F matrix, initialized via xavier initialization.

    This is the recommended way to do it according to the authors of the paper. Includes a method
    for convolution, as well as a method for no additional params.
    """
    assert (
        method == "learnable" or method == "convolution" or method == "no_params"
    ), "The method flag needs to be either 'learnable', 'convolution', or 'no_params'!"
    if method == "convolution":
        conv = nn.Conv1d(
            head_dim,
            head_dim,
            kernel_size=int(input_size / dim),
            stride=int(input_size / dim),
        )
        return conv
    if method == "no_params":
        mat = torch.zeros((input_size, dim))
        torch.nn.init.normal_(mat, mean=0.0, std=1 / dim)
        return mat
    lin = nn.Linear(input_size, dim, bias)
    torch.nn.init.xavier_normal_(lin.weight)
    return lin


class Residual(nn.Module):
    """Implemenation taken from https://github.com/lucidrains/sinkhorn-
    transformer/blob/master/sinkhorn_transformer/sinkhorn_transformer.py However, I do postnorm
    instead of prenorm."""

    def __init__(self, fn, input_channels=0, output_channels=0):
        super().__init__()
        self.fn = fn
        self.resample = (
            nn.Linear(input_channels, output_channels)
            if input_channels != output_channels
            else None
        )
        self.norm = nn.LayerNorm(output_channels)

    def forward(self, tensor, **kwargs):
        if self.resample is not None:
            tensor = self.resample(tensor) + self.fn(tensor, **kwargs)
            tensor = self.norm(tensor)
            return tensor
        tensor = tensor + self.fn(tensor, **kwargs)
        tensor = self.norm(tensor)
        return tensor


class PositionalEmbedding(nn.Module):
    """Standard positional embedding.

    From the paper "Attention is all you need". Changed the constant from 10k to 100k, since this
    may be better for longer sequence lengths.
    """

    def __init__(self, channels):
        super().__init__()
        inv_freq = 1.0 / (100000 ** (torch.arange(0, channels, 2).float() / channels))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, tensor):
        pos = torch.arange(tensor.shape[1], device=tensor.device).type(
            self.inv_freq.type()
        )
        sin_inp = torch.einsum("i,j->ij", pos, self.inv_freq)
        emb = torch.cat((sin_inp.sin(), sin_inp.cos()), dim=-1)
        return emb[None, :, :]


class ProjectInOut(nn.Module):
    """Impelemenation taken from https://github.com/lucidrains/sinkhorn-transformer/blob/73da029589
    65e1a690cb301292c0a3c549687d44/sinkhorn_transformer/sinkhorn_transformer.py#L218."""

    def __init__(self, fn, dim_in, dim_out, project_out=True):
        super().__init__()
        self.fn = fn
        self.project_in = nn.Linear(dim_in, dim_out)
        self.project_out = nn.Linear(dim_out, dim_in) if project_out else identity

    def forward(self, tensor, **kwargs):
        tensor = self.project_in(tensor)
        tensor = self.fn(tensor, **kwargs)
        tensor = self.project_out(tensor)
        return tensor


class FeedForward(nn.Module):
    """Standard Feed Forward Layer."""

    def __init__(
        self, input_channels, output_channels, ff_dim, dropout, activation="gelu"
    ):
        super().__init__()
        self.w_1 = nn.Linear(input_channels, ff_dim)
        self.w_2 = nn.Linear(ff_dim, output_channels)
        self.activation = get_act(activation)
        self.dropout = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, tensor, **kwargs):
        tensor = self.w_1(tensor)
        if self.activation is not None:
            tensor = self.activation(tensor)
        tensor = self.dropout(tensor)
        tensor = self.w_2(tensor)
        tensor = self.dropout2(tensor)
        return tensor


class LinearAttentionHead(nn.Module):
    """Linear attention, as proposed by the linformer paper."""

    def __init__(self, dim, dropout, E_proj, F_proj, causal_mask, full_attention=False):
        super().__init__()
        self.E = E_proj
        self.F = F_proj
        self.dim = dim
        self.dropout = nn.Dropout(dropout)
        self.P_bar = None
        self.full_attention = full_attention
        self.causal_mask = causal_mask
        self.is_proj_tensor = isinstance(E_proj, torch.Tensor)

    def forward(self, Q, K, V, **kwargs):
        """Assume Q, K, V have same dtype E, F are `nn.Linear` modules."""
        input_mask = kwargs["input_mask"] if "input_mask" in kwargs else None
        embeddings_mask = (
            kwargs["embeddings_mask"] if "embeddings_mask" in kwargs else None
        )

        # Instead of classic masking, we have to do this, because the classic mask is of size nxn
        if input_mask is not None:
            # This is for k, v
            mask = input_mask[:, :, None]
            K = K.masked_fill_(~mask, 0.0)
            V = V.masked_fill_(~mask, 0.0)
            del mask

        if embeddings_mask is not None:
            mask = embeddings_mask[:, :, None]
            Q = Q.masked_fill_(~mask, 0.0)
            del mask

        K = K.transpose(1, 2)
        if not self.full_attention:
            if self.is_proj_tensor:
                self.E = self.E.to(K.device)
                K = torch.matmul(K, self.E)
            else:
                K = self.E(K)
        Q = torch.matmul(Q, K)

        P_bar = Q / torch.sqrt(torch.tensor(self.dim).type(Q.type())).to(Q.device)
        if self.causal_mask is not None:
            self.causal_mask = self.causal_mask.to(Q.device)
            P_bar = P_bar.masked_fill_(~self.causal_mask, float("-inf"))
        P_bar = P_bar.softmax(dim=-1)

        # Only save this when visualizing
        if "visualize" in kwargs and kwargs["visualize"] == True:
            self.P_bar = P_bar

        P_bar = self.dropout(P_bar)

        if not self.full_attention:
            V = V.transpose(1, 2)
            if self.is_proj_tensor:
                self.F = self.F.to(V.device)
                V = torch.matmul(V, self.F)
            else:
                V = self.F(V)
            V = V.transpose(1, 2)
        out_tensor = torch.matmul(P_bar, V)

        return out_tensor


class MHAttention(nn.Module):
    """Multihead attention, with each head being a Linformer Head This feeds directly into a feed
    forward head."""

    def __init__(
        self,
        input_size,
        dim,
        channels,
        dim_k,
        nhead,
        dropout,
        checkpoint_level,
        parameter_sharing,
        E_proj,
        F_proj,
        full_attention,
        causal_mask,
        w_o_intermediate_dim=None,
        decoder_mode=False,
        method="learnable",
        flash=False,
    ):
        super().__init__()
        self.heads = nn.ModuleList()
        self.input_size = input_size
        self.dim_k = dim_k
        self.channels = channels
        self.causal_mask = causal_mask
        self.checkpoint_level = checkpoint_level
        self.w_o_intermediate_dim = w_o_intermediate_dim
        if parameter_sharing != "layerwise":
            E_proj = get_EF(input_size, dim_k, method, dim)
            F_proj = (
                get_EF(input_size, dim_k, method, dim)
                if parameter_sharing == "none" or parameter_sharing == "headwise"
                else E_proj
            )

        self.decoder_mode = decoder_mode
        self.to_q = nn.ModuleList()
        self.to_k = nn.ModuleList()
        self.to_v = nn.ModuleList()
        for _ in range(nhead):
            if parameter_sharing == "none":
                E_proj = get_EF(input_size, dim_k, method, dim)
                F_proj = get_EF(input_size, dim_k, method, dim)
            else:
                attn = LinearAttentionHead(
                    dim, dropout, E_proj, F_proj, causal_mask, full_attention
                )
            self.heads.append(attn)
            self.to_q.append(nn.Linear(channels, dim, bias=False))
            self.to_k.append(nn.Linear(channels, dim, bias=False))
            self.to_v.append(nn.Linear(channels, dim, bias=False))
        if w_o_intermediate_dim is None:
            self.w_o = nn.Linear(dim * nhead, channels)
        else:
            self.w_o_1 = nn.Linear(dim * nhead, w_o_intermediate_dim)
            self.w_o_2 = nn.Linear(w_o_intermediate_dim, channels)
        self.mh_dropout = nn.Dropout(dropout)

    def forward(self, tensor, **kwargs):
        batch_size, input_len, channels = tensor.shape
        assert not (
            self.decoder_mode and "embeddings" not in kwargs
        ), "Embeddings must be supplied if decoding"
        assert not (
            "embeddings" in kwargs
            and (
                kwargs["embeddings"].shape[0],
                kwargs["embeddings"].shape[1],
                kwargs["embeddings"].shape[2],
            )
            != (batch_size, input_len, channels)
        ), "Embeddings size must be the same as the input tensor"
        head_outputs = []
        for index, head in enumerate(self.heads):
            Q = self.to_q[index](tensor)
            K = (
                self.to_k[index](tensor)
                if not self.decoder_mode
                else self.to_k[index](kwargs["embeddings"])
            )
            V = (
                self.to_v[index](tensor)
                if not self.decoder_mode
                else self.to_v[index](kwargs["embeddings"])
            )
            if self.checkpoint_level == "C2":
                head_outputs.append(checkpoint(head, Q, K, V))
            else:
                head_outputs.append(head(Q, K, V, **kwargs))
        out = torch.cat(head_outputs, dim=-1)
        if self.w_o_intermediate_dim is None:
            out = self.w_o(out)
        else:
            out = self.w_o_1(out)
            out = self.w_o_2(out)
        out = self.mh_dropout(out)
        return out


class Linformer(nn.Module):
    """My attempt at reproducing the Linformer Paper https://arxiv.org/pdf/2006.04768.pdf."""

    def __init__(
        self,
        input_size,
        channels,
        dim_k,
        dim_ff=256,
        dim_d=None,
        dropout_ff=0.15,
        nhead=4,
        depth=1,
        dropout=0.1,
        activation="gelu",
        checkpoint_level="C0",
        parameter_sharing="layerwise",
        k_reduce_by_layer=0,
        full_attention=False,
        include_ff=True,
        w_o_intermediate_dim=None,
        decoder_mode=False,
        causal=False,
        method="learnable",
        ff_intermediate=None,
        attention_type="linear",
    ):
        super().__init__()
        assert (
            activation == "gelu" or activation == "relu"
        ), "Only gelu and relu activations supported for now"
        assert (
            checkpoint_level == "C0"
            or checkpoint_level == "C1"
            or checkpoint_level == "C2"
        ), "Checkpoint level has to be either C0, C1, or C2."
        assert (
            parameter_sharing == "none"
            or parameter_sharing == "headwise"
            or parameter_sharing == "kv"
            or parameter_sharing == "layerwise"
        ), "The `parameter_sharing` flag has to be either 'none', 'headwise', 'kv', or 'layerwise'."
        assert (
            channels % nhead == 0 if dim_d is None else True
        ), "If `dim_d` is not set to a custom value, `channels` must be divisible by `nhead`!"
        assert not (
            ff_intermediate and parameter_sharing == "layerwise"
        ), "Parameter sharing must not be layerwise if ff_intermediate is enabled!"
        assert not (
            ff_intermediate and decoder_mode
        ), "Raising the dimension in the middle cannot be done in the decoder!"

        layers = nn.ModuleList()
        self.decoder_mode = decoder_mode
        self.input_size = input_size
        self.channels = channels
        self.checkpoint_level = checkpoint_level
        self.depth = depth
        self.nhead = nhead

        head_dim = channels // nhead if dim_d is None else dim_d

        E_proj = get_EF(input_size, dim_k, method, head_dim)
        causal_mask = (
            gen_causal_mask(input_size, dim_k, full_attention) if causal else None
        )
        # If we want causal but only with the encoder
        causal_enc = (
            gen_causal_mask(input_size, dim_k, full_attention)
            if (causal and not decoder_mode)
            else None
        )
        if attention_type == "flash":
            get_attn = lambda attn_channels, curr_dim_k: Attention(
                dim=input_size,
                dim_head=head_dim,
                heads=nhead,
                flash=True,
            )
            get_attn_context = lambda attn_channels, curr_dim_k: Attention(
                dim=input_size,
                dim_head=head_dim,
                heads=nhead,
                flash=True,
            )
        elif attention_type == "linear":
            get_attn = lambda attn_channels, curr_dim_k: MHAttention(
                input_size,
                head_dim,
                attn_channels,
                curr_dim_k,
                nhead,
                dropout,
                checkpoint_level,
                parameter_sharing,
                E_proj,
                E_proj,
                full_attention,
                causal_enc,
                w_o_intermediate_dim,
                decoder_mode=False,
                method=method,
            )
            get_attn_context = lambda attn_channels, curr_dim_k: MHAttention(
                input_size,
                head_dim,
                attn_channels,
                curr_dim_k,
                nhead,
                dropout,
                checkpoint_level,
                parameter_sharing,
                E_proj,
                E_proj,
                full_attention,
                causal_mask,
                w_o_intermediate_dim,
                decoder_mode=True,
                method=method,
            )
        else:
            get_attn = lambda attn_channels, curr_dim_k: MHAttention(
                input_size,
                head_dim,
                attn_channels,
                curr_dim_k,
                nhead,
                dropout,
                checkpoint_level,
                parameter_sharing,
                E_proj,
                E_proj,
                full_attention,
                causal_enc,
                w_o_intermediate_dim,
                decoder_mode=False,
                method=method,
            )
            get_attn_context = lambda attn_channels, curr_dim_k: MHAttention(
                input_size,
                head_dim,
                attn_channels,
                curr_dim_k,
                nhead,
                dropout,
                checkpoint_level,
                parameter_sharing,
                E_proj,
                E_proj,
                full_attention,
                causal_mask,
                w_o_intermediate_dim,
                decoder_mode=True,
                method=method,
            )
        get_ff = lambda input_channels, output_channels: FeedForward(
            input_channels, output_channels, dim_ff, dropout_ff, activation
        )

        for index in range(depth):
            input_channels = (
                ff_intermediate
                if (index != 0 and ff_intermediate is not None) and not decoder_mode
                else channels
            )
            output_channels = (
                ff_intermediate
                if (index != depth - 1 and ff_intermediate is not None)
                and not decoder_mode
                else channels
            )
            # TODO: Change the input and output channels here
            attn_layer = get_attn(
                input_channels, max(1, dim_k - index * k_reduce_by_layer)
            )
            ff_layer = get_ff(input_channels, output_channels)

            attn_layer, ff_layer = map(
                lambda res_ch_in, res_ch_out, fn: Residual(fn, res_ch_in, res_ch_out),
                (input_channels, input_channels),
                (input_channels, output_channels),
                (attn_layer, ff_layer),
            )

            if include_ff:
                layers.extend([attn_layer, ff_layer])
            else:
                layers.extend([attn_layer])

            if not self.decoder_mode:
                continue

            attn_context = get_attn_context(
                channels, max(1, dim_k - index * k_reduce_by_layer)
            )
            ff_context = get_ff(channels, channels)

            attn_context, ff_context = map(
                lambda fn: Residual(fn, channels, channels), (attn_context, ff_context)
            )

            if include_ff:
                layers.extend([attn_context, ff_context])
            else:
                layers.extend([attn_context])

        self.seq = layers

    def forward(self, tensor, **kwargs):
        """Input is (batch_size, seq_len, channels)"""
        bt, n, c = tensor.shape
        assert (
            n == self.input_size
        ), "This tensor is of the wrong size. Dimension 1 has to match the `input_size` flag"
        assert (
            c == self.channels
        ), "This tensor is of the wrong size. Dimension 2 has to match the `channels` flag"
        assert (
            self.checkpoint_level == "C0" if kwargs else True
        ), "Cannot run checkpointing when using kwargs. Please set the checkpoint level to `C0`"
        assert (
            "embeddings" not in kwargs or self.decoder_mode
        ), "If decoding, needs to be initialized with `decoder_mode=True`"

        for layer in self.seq:
            if self.checkpoint_level != "C0":
                tensor = checkpoint(layer, tensor)
            else:
                tensor = layer(tensor, **kwargs)
        return tensor


class LinformerLM(nn.Module):
    """A wrapper function to accept LM tasks, inspired by https://github.com/lucidrains/sinkhorn-
    transformer."""

    def __init__(
        self,
        num_tokens,
        input_size,
        channels,
        dim_k=64,
        dim_ff=1024,
        dim_d=None,
        dropout_ff=0.1,
        dropout_tokens=0.1,
        nhead=4,
        depth=2,
        ff_intermediate=None,
        dropout=0.05,
        activation="gelu",
        checkpoint_level="C0",
        parameter_sharing="layerwise",
        k_reduce_by_layer=0,
        full_attention=False,
        include_ff=True,
        w_o_intermediate_dim=None,
        emb_dim=None,
        return_emb=False,
        decoder_mode=False,
        causal=False,
        method="learnable",
    ):
        super().__init__()
        emb_dim = channels if emb_dim is None else emb_dim

        self.input_size = input_size

        self.to_token_emb = nn.Embedding(num_tokens, emb_dim)
        self.pos_emb = PositionalEmbedding(emb_dim)
        self.linformer = Linformer(
            input_size,
            channels,
            dim_k=dim_k,
            dim_ff=dim_ff,
            dim_d=dim_d,
            dropout_ff=dropout_ff,
            nhead=nhead,
            depth=depth,
            dropout=dropout,
            ff_intermediate=ff_intermediate,
            activation=activation,
            checkpoint_level=checkpoint_level,
            parameter_sharing=parameter_sharing,
            k_reduce_by_layer=k_reduce_by_layer,
            full_attention=full_attention,
            include_ff=include_ff,
            w_o_intermediate_dim=w_o_intermediate_dim,
            decoder_mode=decoder_mode,
            causal=causal,
            method=method,
        )

        if emb_dim != channels:
            self.linformer = ProjectInOut(self.linformer, emb_dim, channels)

        self.to_logits = identity if return_emb else nn.Linear(emb_dim, num_tokens)
        self.dropout_tokens = nn.Dropout(dropout_tokens)

    def forward(self, tensor, **kwargs):
        """Input is (batch_size, seq_len), and all items are ints from [0, num_tokens-1]"""
        tensor = self.to_token_emb(tensor)
        tensor = self.pos_emb(tensor).type(tensor.type()) + tensor
        tensor = self.dropout_tokens(tensor)
        tensor = self.linformer(tensor, **kwargs)
        tensor = self.to_logits(tensor)
        return tensor


class LinformerEncDec(nn.Module):
    """A complete seq -> seq translation task.

    Complete with an encoder and a decoder module.
    """

    def __init__(
        self,
        enc_num_tokens,
        enc_input_size,
        enc_channels,
        dec_num_tokens,
        dec_input_size,
        dec_channels,
        enc_dim_k=64,
        enc_dim_ff=1024,
        enc_dim_d=None,
        enc_ff_intermediate=None,
        dec_ff_intermediate=None,
        enc_dropout_ff=0.1,
        enc_nhead=4,
        enc_depth=2,
        enc_dropout=0.05,
        enc_parameter_sharing="layerwise",
        enc_k_reduce_by_layer=0,
        enc_full_attention=False,
        enc_include_ff=True,
        enc_w_o_intermediate_dim=None,
        enc_emb_dim=None,
        enc_method="learnable",
        dec_dim_k=64,
        dec_dim_ff=1024,
        dec_dim_d=None,
        dec_dropout_ff=0.1,
        dec_nhead=4,
        dec_depth=2,
        dec_dropout=0.05,
        dec_parameter_sharing="layerwise",
        dec_k_reduce_by_layer=0,
        dec_full_attention=False,
        dec_include_ff=True,
        dec_w_o_intermediate_dim=None,
        dec_emb_dim=None,
        dec_method="learnable",
        activation="gelu",
        checkpoint_level="C0",
    ):
        super().__init__()
        self.encoder = LinformerLM(
            num_tokens=enc_num_tokens,
            input_size=enc_input_size,
            channels=enc_channels,
            dim_d=enc_dim_d,
            dim_ff=enc_dim_ff,
            dim_k=enc_dim_k,
            dropout_ff=enc_dropout_ff,
            nhead=enc_nhead,
            depth=enc_depth,
            dropout=enc_dropout,
            parameter_sharing=enc_parameter_sharing,
            k_reduce_by_layer=enc_k_reduce_by_layer,
            ff_intermediate=enc_ff_intermediate,
            full_attention=enc_full_attention,
            include_ff=enc_include_ff,
            w_o_intermediate_dim=enc_w_o_intermediate_dim,
            emb_dim=enc_emb_dim,
            return_emb=True,
            activation=activation,
            checkpoint_level=checkpoint_level,
            method=enc_method,
        )
        self.decoder = LinformerLM(
            num_tokens=dec_num_tokens,
            input_size=dec_input_size,
            channels=dec_channels,
            dim_d=dec_dim_d,
            dim_ff=dec_dim_ff,
            dim_k=dec_dim_k,
            dropout_ff=dec_dropout_ff,
            nhead=dec_nhead,
            depth=dec_depth,
            dropout=dec_dropout,
            ff_intermediate=dec_ff_intermediate,
            parameter_sharing=dec_parameter_sharing,
            k_reduce_by_layer=dec_k_reduce_by_layer,
            method=dec_method,
            full_attention=dec_full_attention,
            include_ff=dec_include_ff,
            w_o_intermediate_dim=dec_w_o_intermediate_dim,
            emb_dim=dec_emb_dim,
            decoder_mode=True,
            causal=True,
            activation=activation,
            checkpoint_level=checkpoint_level,
        )

    def forward(self, x, y=None, **kwargs):
        """Input is (batch_size, seq_len), and all items are ints from [0, num_tokens-1]"""
        encoder_output = self.encoder(x, **kwargs)
        y = y if y is not None else x
        return self.decoder(y, embeddings=encoder_output)


class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, num_layers=2):
        super(TransformerClassifier, self).__init__()

        self.transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim, nhead=3
        )
        self.transformer_encoder = nn.TransformerEncoder(
            self.transformer_encoder_layer, num_layers=num_layers
        )

        # Pooling layer (Global Average Pooling)
        self.pooling = nn.AdaptiveAvgPool1d(1)  # Pooling across the time dimension

        # Fully connected layer
        self.fc = nn.Linear(input_dim, hidden_dim)

        # Output layer
        self.output_layer = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # x: [batch_size, sequence_length, input_dim]
        x = x.permute(1, 0, 2)
        x = self.transformer_encoder(x)
        x = x.permute(
            1, 2, 0
        )  # Change the dimensions for pooling layer (batch_size, input_dim, sequence_length)
        x = self.pooling(x).squeeze(-1)  # Pool across the sequence_length dimension
        x = torch.relu(self.fc(x))
        x = self.output_layer(x)
        x = torch.softmax(x, dim=-1)
        return x

class AttentionPooling(nn.Module):
    def __init__(self, input_dim):
        super(AttentionPooling, self).__init__()
        self.attention_weights = nn.Linear(input_dim, 1)  # Project to scalar for each token

    def forward(self, x):
        # x: [sequence_length, batch_size, input_dim]
        attention_scores = self.attention_weights(x).squeeze(-1)  # [sequence_length, batch_size]
        attention_scores = torch.softmax(attention_scores, dim=0)  # Normalize across sequence
        weighted_sum = torch.sum(attention_scores.unsqueeze(-1) * x, dim=0)  # Weighted sum
        return weighted_sum  # [batch_size, input_dim]

class TransformerClassifierWithToken(nn.Module):
    def __init__(self, input_dim=200, hidden_dim=256, num_classes=7, num_layers=4, nhead=8, dropout=0.2):
        """
        A transformer classifier with conv downsampling and a [CLS] pooling token.
        Args:
            input_dim:    Feature size per token (e.g. 200).
            hidden_dim:   Transformer embedding dimension.
            num_classes:  Number of output classes.
            num_layers:   Number of Transformer encoder layers.
            nhead:        Attention heads (should divide hidden_dim).
            dropout:      Dropout rate in transformer and classification head.
        """
        super().__init__()
        # 1D convolutions to downsample by factor 2^3 = 8 (4096→512) and project to hidden_dim
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, stride=2, padding=1)
        self.bn1   = nn.BatchNorm1d(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1)
        self.bn2   = nn.BatchNorm1d(hidden_dim)
        self.conv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1)
        self.bn3   = nn.BatchNorm1d(hidden_dim)
        self.relu  = nn.ReLU(inplace=True)

        # Learnable [CLS] token for classification pooling
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead,
                                                   dim_feedforward=hidden_dim*4,
                                                   dropout=dropout,
                                                   activation='relu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Classification head
        self.class_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

        # Initialize the classification token
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x, pretrain=False):
        """
        x: [batch_size, seq_len=4096, input_dim]
        pretrain: If True, returns features before classification head for pre-training
        Returns logits: [batch_size, num_classes] or features: [batch_size, hidden_dim]
        """
        # [B, L, D_in] -> [B, D_in, L] for Conv1d
        x = x.transpose(1, 2)  # [B, input_dim, 4096]

        # Convolutional downsampling
        x = self.relu(self.bn1(self.conv1(x)))  # [B, hidden_dim, 2048]
        x = self.relu(self.bn2(self.conv2(x)))  # [B, hidden_dim, 1024]
        x = self.relu(self.bn3(self.conv3(x)))  # [B, hidden_dim, 512]

        # [B, hidden_dim, 512] -> [B, 512, hidden_dim]
        x = x.transpose(1, 2)                 # [B, seq=512, hidden_dim]
        bsz, seq_new, _ = x.shape

        # Prepend [CLS] token
        cls_tokens = self.cls_token.expand(bsz, -1, -1)  # [B, 1, hidden_dim]
        x = torch.cat([cls_tokens, x], dim=1)            # [B, 513, hidden_dim]

        # Add sinusoidal positional encoding
        pe = self._get_positional_encoding(x.size(1), x.device)
        x = x + pe  # [B, 513, hidden_dim]

        # Transformer expects [seq, batch, hidden_dim]
        x = x.transpose(0, 1)  # [513, B, hidden_dim]
        x = self.transformer(x)  # [513, B, hidden_dim]

        # Use the [CLS] token (first token) output for prediction
        cls_out = x[0]            # [B, hidden_dim]
        cls_out = self.class_dropout(cls_out)
        
        if pretrain:
            # Return features before classification head for pre-training
            return cls_out  # [B, hidden_dim]
        else:
            # Return classification logits for supervised training
            logits = self.fc(cls_out) # [B, num_classes]
            return logits

    def _get_positional_encoding(self, seq_len, device):
        """
        Generate sinusoidal positional encoding [seq_len, hidden_dim].
        """
        hidden_dim = self.fc.in_features
        pe = torch.zeros(seq_len, hidden_dim, device=device)
        position = torch.arange(seq_len, dtype=torch.float, device=device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_dim, 2, device=device).float() * 
                             -(math.log(10000.0) / hidden_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

#class TransformerClassifierWithToken(nn.Module):
#    def __init__(self, input_dim, hidden_dim, num_classes, num_layers, nhead):
#        super(TransformerClassifierWithToken, self).__init__()
#        
#        self.transformer_encoder_layer = nn.TransformerEncoderLayer(
#            #d_model=input_dim, nhead=nhead
#            d_model=input_dim, nhead=nhead,dropout=0.013, dim_feedforward=4096
#        )
#        self.transformer_encoder = nn.TransformerEncoder(
#            self.transformer_encoder_layer, num_layers=num_layers
#        )
#
#        # Pooling layer (Global Average Pooling)
#        self.pooling = nn.AdaptiveAvgPool1d(1)  # Pooling across the time dimension
#
#        # Attention Pooling
#        self.attention_pooling = AttentionPooling(input_dim)
#
#        # Attention Pooling
#        self.attention_weights = nn.Linear(input_dim, 1)  # Project to scalar for each token
#
#
#        # Fully connected layer
#        self.fc = nn.Linear(input_dim, hidden_dim)
#        # Classification token embedding
#        self.classification_token = nn.Parameter(torch.randn(1, 1, input_dim))
#
#        # Output layer
#        self.output_layer = nn.Linear(hidden_dim, num_classes)
#
#    def forward(self, x, prediction = False):
#        # x: [batch_size, sequence_length, input_dim]
#        x = x.permute(1, 0, 2)
#        # x: [sequence_length, batch_size, input_dim]
#        batch_size = x.shape[1]
#
#        # Add classification token to the input sequence
#        classification_token = self.classification_token.expand(1, batch_size, -1)
#
#        # Add classification token to the input sequence
#
#        x = torch.cat([classification_token, x], dim=0)
#
#        x = self.transformer_encoder(x)
#
#        # Attention Pooling
#        attention_scores = self.attention_weights(x).squeeze(-1)  # [sequence_length + 1, batch_size]
#        attention_scores = torch.softmax(attention_scores, dim=0)  # Normalize across sequence
#        pooled_output = torch.sum(attention_scores.unsqueeze(-1) * x, dim=0)  # Weighted sum: [batch_size, input_dim]
#
#        # Fully connected and output layers
#        x = torch.relu(self.fc(pooled_output))
#        x = self.output_layer(x)
#        if prediction:
#            return x, torch.softmax(x, dim=-1)
#        x = torch.softmax(x, dim=-1)
#        return x
#
#        ## Extract the output of the classification token after Transformer encoder
#        #classification_token_output = x[0:1, :, :].squeeze(
#        #    0
#        #)  # Output for classification token (1, batch_size, input_dim)
#
#        #x = torch.relu(self.fc(classification_token_output))
#        #x = self.output_layer(x)
#        #x = torch.softmax(x, dim=-1)
#        #return x


class TransformerClassifierWithLinear(nn.Module):
    def __init__(
        self, input_dim, num_of_samples, hidden_dim, num_classes, num_layers=2
    ):
        super(TransformerClassifierWithLinear, self).__init__()

        self.transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim, nhead=3
        )
        self.transformer_encoder = nn.TransformerEncoder(
            self.transformer_encoder_layer, num_layers=num_layers
        )

        # Fully connected layer
        self.output_layer = nn.Linear(input_dim * num_of_samples, num_classes)

    def forward(self, x):
        x = self.transformer_encoder(x)
        x = x.flatten(1)

        logits = self.output_layer(x)
        x = torch.softmax(logits, dim=-1)
        return logits


class LinformerWithLinearClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        input_size: int = 4096,
        channels: int = 99,
        dim_k: int = 64,
        dim_ff: int = 64,
        dim_d: int = 512,
        nhead: int = 8,
        depth: int = 6,
        activation: str = "gelu",
        checkpoint_level: str = "C0",
        full_attention: bool = True,
        include_ff: bool = True,
        parameter_sharing: bool = None,
        attention_type: str = "linear",
    ):
        super(LinformerWithLinearClassifier, self).__init__()

        self.linformer = Linformer(
            input_size=input_size,
            channels=channels,
            dim_k=dim_k,
            dim_ff=dim_ff,
            dim_d=dim_d,
            nhead=nhead,
            depth=depth,
            activation=activation,
            checkpoint_level=checkpoint_level,
            full_attention=full_attention,
            include_ff=include_ff,
            parameter_sharing=parameter_sharing,
            attention_type=attention_type,
        )
        self.classifier = MyModel1(
            input_size=input_size * channels, num_classes=num_classes
        )

    def forward(self, x):
        x = self.linformer(x)
        x = x.flatten(start_dim=1)
        # output = self.classifier(y)
        logits = self.classifier(x)
        return logits


class LinformerWithTokenClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        input_size: int = 4096,
        channels: int = 99,
        dim_k: int = 64,
        dim_ff: int = 64,
        dim_d: int = 512,
        nhead: int = 8,
        depth: int = 6,
        activation: str = "gelu",
        checkpoint_level: str = "C0",
        full_attention: bool = True,
        include_ff: bool = True,
        parameter_sharing: bool = None,
    ):
        super(LinformerWithTokenClassifier, self).__init__()

        self.linformer = Linformer(
            input_size=input_size,
            channels=channels,
            dim_k=dim_k,
            dim_ff=dim_ff,
            dim_d=dim_d,
            nhead=nhead,
            depth=depth,
            activation=activation,
            checkpoint_level=checkpoint_level,
            full_attention=full_attention,
            include_ff=include_ff,
            parameter_sharing=parameter_sharing,
        )
        # Fully connected layer
        self.fc = nn.Linear(channels, dim_d)
        # Classification token embedding
        self.classification_token = nn.Parameter(torch.randn(1, 1, channels))

        # Output layer
        self.output_layer = nn.Linear(dim_d, num_classes)

    def forward(self, x):
        x = x.permute(1, 0, 2)
        # x: [sequence_length, batch_size, input_dim]
        batch_size = x.shape[1]

        # Add classification token to the input sequence
        classification_token = self.classification_token.expand(1, batch_size, -1)

        # Add classification token to the input sequence

        x = torch.cat([classification_token, x], dim=0)

        x = self.linformer(x)
        # Extract the output of the classification token after Transformer encoder
        classification_token_output = x[0:1, :, :].squeeze(
            0
        )  # Output for classification token (1, batch_size, input_dim)

        x = torch.softmax(self.fc(classification_token_output), dim=-1)
        return x
