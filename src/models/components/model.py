import torch
import torch.nn as nn

from src.models.components.embed_regularize import embedded_dropout
from src.models.components.locked_dropout import LockedDropout
from src.models.components.torchqrnn.qrnn import QRNNLayer
from src.models.components.weight_drop import WeightDrop


class RNNModel(nn.Module):
    """Container module with an encoder, a recurrent module, and a decoder."""

    def __init__(
        self,
        rnn_type,
        ntoken,
        ninp,
        nhid,
        nlayers,
        dropout=0.5,
        dropouth=0.5,
        dropouti=0.5,
        dropoute=0.1,
        wdrop=0,
        tie_weights=False,
    ):
        super().__init__()
        self.lockdrop = LockedDropout()
        self.idrop = nn.Dropout(dropouti)
        self.hdrop = nn.Dropout(dropouth)
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.Embedding(ntoken, ninp)
        assert rnn_type in ["LSTM", "QRNN", "GRU"], "RNN type is not supported"
        if rnn_type == "LSTM":
            self.rnns = [
                torch.nn.LSTM(
                    ninp if layer == 0 else nhid,
                    nhid if layer != nlayers - 1 else (ninp if tie_weights else nhid),
                    1,
                    dropout=0,
                )
                for layer in range(nlayers)
            ]
            if wdrop:
                self.rnns = [WeightDrop(rnn, ["weight_hh_l0"], dropout=wdrop) for rnn in self.rnns]
        if rnn_type == "GRU":
            self.rnns = [
                torch.nn.GRU(
                    ninp if layer == 0 else nhid,
                    nhid if layer != nlayers - 1 else ninp,
                    1,
                    dropout=0,
                )
                for layer in range(nlayers)
            ]
            if wdrop:
                self.rnns = [WeightDrop(rnn, ["weight_hh_l0"], dropout=wdrop) for rnn in self.rnns]
        elif rnn_type == "QRNN":
            self.rnns = [
                QRNNLayer(
                    input_size=ninp if layer == 0 else nhid,
                    hidden_size=nhid if layer != nlayers - 1 else (ninp if tie_weights else nhid),
                    save_prev_x=True,
                    zoneout=0,
                    window=2 if layer == 0 else 1,
                    output_gate=True,
                )
                for layer in range(nlayers)
            ]
            for rnn in self.rnns:
                rnn.linear = WeightDrop(rnn.linear, ["weight"], dropout=wdrop)
        # print(self.rnns)
        self.rnns = torch.nn.ModuleList(self.rnns)
        # self.decoder = nn.Linear(nhid, ntoken) ## original network
        self.decoder = nn.Linear(nhid, ntoken)

        # Optionally tie weights as in:
        # "Using the Output Embedding to Improve Language Models" (Press & Wolf 2016)
        # https://arxiv.org/abs/1608.05859
        # and
        # "Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling" (Inan et al. 2016)
        # https://arxiv.org/abs/1611.01462
        if tie_weights:
            # if nhid != ninp:
            #    raise ValueError('When using the tied flag, nhid must be equal to emsize')
            self.decoder.weight = self.encoder.weight

        self.init_weights()

        self.rnn_type = rnn_type
        self.ninp = ninp
        self.nhid = nhid
        self.nlayers = nlayers
        self.dropout = dropout
        self.dropouti = dropouti
        self.dropouth = dropouth
        self.dropoute = dropoute
        self.tie_weights = tie_weights

    def reset(self):
        if self.rnn_type == "QRNN":
            [r.reset() for r in self.rnns]

    def init_weights(self):
        initrange = 0.1
        self.encoder.weight.data.uniform_(-initrange, initrange)
        self.decoder.bias.data.fill_(0)
        self.decoder.weight.data.uniform_(-initrange, initrange)

    def forward(
        self, input, hidden, return_h=True, batch_size_of_sample=4096, classification=True
    ):
        emb = embedded_dropout(self.encoder, input, dropout=self.dropoute if self.training else 0)
        emb = self.lockdrop(emb, self.dropouti)
        raw_output = emb
        new_hidden = []
        raw_outputs = []
        outputs = []
        for layer, rnn in enumerate(self.rnns):
            current_input = raw_output
            raw_output, new_h = rnn(raw_output, hidden[layer])
            new_hidden.append(new_h)
            raw_outputs.append(raw_output)
            if layer != self.nlayers - 1:
                raw_output = self.lockdrop(raw_output, self.dropouth)
                outputs.append(raw_output)
        hidden1 = new_hidden
        output = self.lockdrop(raw_output, self.dropout)
        outputs.append(output)
        result = output.view(output.size(0) * output.size(1), output.size(2))
        return result, hidden1, raw_outputs, outputs, output

    def init_hidden(self, bsz):
        weight = next(self.parameters()).data
        if self.rnn_type == "LSTM":
            return [
                (
                    weight.new(
                        1,
                        bsz,
                        self.nhid
                        if layer != self.nlayers - 1
                        else (self.ninp if self.tie_weights else self.nhid),
                    ).zero_(),
                    weight.new(
                        1,
                        bsz,
                        self.nhid
                        if layer != self.nlayers - 1
                        else (self.ninp if self.tie_weights else self.nhid),
                    ).zero_(),
                )
                for layer in range(self.nlayers)
            ]
        elif self.rnn_type == "QRNN" or self.rnn_type == "GRU":
            return [
                weight.new(
                    1,
                    bsz,
                    self.nhid
                    if layer != self.nlayers - 1
                    else (self.ninp if self.tie_weights else self.nhid),
                ).zero_()
                for layer in range(self.nlayers)
            ]


class ClassifierModel(nn.Module):
    def __init__(
        self,
        nClasses: int = 7,
    ):
        super().__init__()

        self.conv1_r = nn.Conv1d(
            in_channels=4096, out_channels=1024, kernel_size=5, padding=1, stride=1
        )
        self.batchnorm1_r = nn.BatchNorm1d(1024)
        self.conv2_r = nn.Conv1d(
            in_channels=1024, out_channels=256, kernel_size=7, padding=0, stride=1
        )
        self.batchnorm2_r = nn.BatchNorm1d(256)
        self.conv3_r = nn.Conv1d(
            in_channels=256, out_channels=128, kernel_size=9, padding=0, stride=2
        )
        self.batchnorm3_r = nn.BatchNorm1d(128)
        self.conv4_r = nn.Conv1d(
            in_channels=128, out_channels=64, kernel_size=7, padding=0, stride=1
        )
        self.batchnorm4_r = nn.BatchNorm1d(64)
        self.conv5_r = nn.Conv1d(
            in_channels=64, out_channels=64, kernel_size=2, padding=0, stride=1
        )
        self.batchnorm5_r = nn.BatchNorm1d(64)

        self.conv1_s = nn.Conv1d(
            in_channels=32, out_channels=32, kernel_size=3, padding=0, stride=1
        )
        self.batchnorm1_s = nn.BatchNorm1d(32)
        self.conv2_s = nn.Conv1d(
            in_channels=32, out_channels=64, kernel_size=7, padding=0, stride=2
        )
        self.batchnorm2_s = nn.BatchNorm1d(64)
        self.conv3_s = nn.Conv1d(
            in_channels=64, out_channels=128, kernel_size=9, padding=0, stride=4
        )
        self.batchnorm3_s = nn.BatchNorm1d(128)
        self.conv4_s = nn.Conv1d(
            in_channels=128, out_channels=128, kernel_size=17, padding=0, stride=8
        )
        self.batchnorm4_s = nn.BatchNorm1d(128)
        self.conv5_s = nn.Conv1d(
            in_channels=128, out_channels=64, kernel_size=15, padding=0, stride=4
        )
        self.batchnorm5_s = nn.BatchNorm1d(64)
        self.conv6_s = nn.Conv1d(
            in_channels=64, out_channels=64, kernel_size=12, padding=0, stride=1
        )
        self.batchnorm6_s = nn.BatchNorm1d(64)
        self.classifier2 = nn.Bilinear(64, 64, nClasses * 32)
        self.batchnorm2 = nn.BatchNorm1d(nClasses * 32)
        self.classifier5 = nn.Linear(nClasses * 32, nClasses)
        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.classifier2.bias.data.fill_(0)
        self.classifier2.weight.data.uniform_(-initrange, initrange)
        self.classifier5.bias.data.fill_(0)
        self.classifier5.weight.data.uniform_(-initrange, initrange)

    def forward(self, hidden, return_h=True, batch_size_of_sample=4096, classification=True):
        input = None
        if classification:
            input = (
                hidden[-1]
                .transpose(0, 1)
                .contiguous()
                .view(int(hidden[-1].transpose(0, 1).size(0) / batch_size_of_sample), -1, 32)
            )
            res_r = torch.relu(self.batchnorm1_r(self.conv1_r(input)))
            res_r = torch.relu(self.batchnorm2_r(self.conv2_r(res_r)))
            res_r = torch.relu(self.batchnorm3_r(self.conv3_r(res_r)))
            res_r = torch.relu(self.batchnorm4_r(self.conv4_r(res_r)))
            res_r = torch.relu(self.batchnorm5_r(self.conv5_r(res_r)).squeeze(2))
            res_s = torch.relu(self.batchnorm1_s(self.conv1_s(input.transpose(1, 2).contiguous())))
            res_s = torch.relu(self.batchnorm2_s(self.conv2_s(res_s)))
            res_s = torch.relu(self.batchnorm3_s(self.conv3_s(res_s)))
            res_s = torch.relu(self.batchnorm4_s(self.conv4_s(res_s)))
            res_s = torch.relu(self.batchnorm5_s(self.conv5_s(res_s)))
            res_s = torch.relu(self.batchnorm6_s(self.conv6_s(res_s)).squeeze(2))

            result = self.classifier2(res_r, res_s)
            # adaptation for syncbatch norm with squeeze unsqueeze
            result = self.batchnorm2(result.unsqueeze(-1)).squeeze(-1)
            return self.classifier5(torch.relu(result))

    def init_hidden(self, bsz):
        weight = next(self.parameters()).data
        if self.rnn_type == "LSTM":
            return [
                (
                    weight.new(
                        1,
                        bsz,
                        self.nhid
                        if layer != self.nlayers - 1
                        else (self.ninp if self.tie_weights else self.nhid),
                    ).zero_(),
                    weight.new(
                        1,
                        bsz,
                        self.nhid
                        if layer != self.nlayers - 1
                        else (self.ninp if self.tie_weights else self.nhid),
                    ).zero_(),
                )
                for layer in range(self.nlayers)
            ]
        elif self.rnn_type == "QRNN" or self.rnn_type == "GRU":
            return [
                weight.new(
                    1,
                    bsz,
                    self.nhid
                    if layer != self.nlayers - 1
                    else (self.ninp if self.tie_weights else self.nhid),
                ).zero_()
                for layer in range(self.nlayers)
            ]
