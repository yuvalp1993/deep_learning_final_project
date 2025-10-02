import torch
import torch.nn as nn


class ConvClassificationHead1(nn.Module):
    def __init__(self, input_shape, num_classes):
        super(ConvClassificationHead, self).__init__()
        # Convert input_shape to tuple if it is an integer
        if isinstance(input_shape, int):
            input_shape = (1, input_shape)

        # Define convolutional layers
        self.conv1 = nn.Conv1d(input_shape[1], 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1)

        # Define max pooling layer
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # Define fully connected layers
        self.fc1 = nn.Linear(128 * (input_shape[0] // 8), 512)
        self.fc2 = nn.Linear(512, num_classes)

        # Define activation function
        self.relu = nn.ReLU()

    def forward(self, x):
        # Pass input through convolutional layers
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.pool(x)

        # Flatten output and pass through fully connected layers
        x = x.view(-1, 128 * (x.shape[2] // 8))
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x


class ConvClassificationHead(nn.Module):
    def __init__(self, input_shape, num_classes):
        super(ConvClassificationHead, self).__init__()

        # Define convolutional layers
        self.conv1 = nn.Conv1d(-1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1)

        # Define max pooling layer
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # Define fully connected layers
        self.fc1 = nn.Linear(128 * (input_shape[0] // 8) * (input_shape[1] // 8), 512)
        self.fc2 = nn.Linear(512, num_classes)

        # Define activation function
        self.relu = nn.ReLU()

    def forward(self, x):
        # Pass input through convolutional layers
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.pool(x)

        # Flatten output and pass through fully connected layers
        x = x.view(-1, 128 * (x.shape[2] // 8) * (x.shape[1] // 8))
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x


class DeepClassificationHead(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = nn.ReLU()(x)
        x = self.fc2(x)
        x = nn.ReLU()(x)
        x = self.fc3(x)
        return x


import torch.nn as nn


class GradualClassificationHead(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super().__init__()
        self.fc_layers = nn.ModuleList()
        for i, hidden_size in enumerate(hidden_sizes):
            if i == 0:
                fc_layer = nn.Linear(input_size, hidden_size)
            else:
                fc_layer = nn.Linear(hidden_sizes[i - 1], hidden_size)
            self.fc_layers.append(fc_layer)
        self.output_layer = nn.Linear(hidden_sizes[-1], output_size)

    def forward(self, x):
        for fc_layer in self.fc_layers:
            x = fc_layer(x)
            x = nn.functional.relu(x)
        x = self.output_layer(x)
        x = nn.functional.softmax(x, dim=1)
        return x


class MyModel1(nn.Module):
    def __init__(self, input_size, num_classes):
        super(MyModel1, self).__init__()
        self.fc1 = nn.Linear(input_size, num_classes)
        self.dropout = nn.Dropout(p=0.2)
        # self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = nn.functional.relu(x)
        # x = self.dropout(x)
        # x = self.fc2(x)
        # x = nn.functional.softmax(x, dim=1)
        return x


class MyModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super(MyModel, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.fc1 = nn.Linear(101374 * 32, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv1(x)
        x = nn.functional.relu(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = nn.functional.relu(x)
        x = self.pool2(x)
        x = x.view(
            -1, 101374 * 32
        )  # calculate the output size of the last convolutional layer
        x = self.fc1(x)
        x = nn.functional.relu(x)
        x = self.fc2(x)
        x = nn.functional.softmax(x, dim=1)
        return x


class ConvolutionalHead(nn.Module):
    def __init__(self, in_channels, in_depth, num_classes):
        super(ConvolutionalHead, self).__init__()

        self.conv1 = nn.Conv1d(in_channels, 512, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm1d(512)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(512, 256, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm1d(256)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv1d(256, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.relu3 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.fc = nn.Linear(in_depth * 128, num_classes)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        # x = self.pool1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        # x = self.pool2(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        # x = self.pool3(x)

        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.softmax(x)
        return x


class BilinearConvHead(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        self.dim1_conv = nn.Sequential(
            nn.Conv1d(input_shape[0], 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(512, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(256, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.dim2_conv = nn.Sequential(
            nn.Conv1d(input_shape[1], 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.concat_linear = nn.Sequential(
            nn.Bilinear(64, 64, num_classes * 32),
            nn.BatchNorm1d(num_classes * 32),
            nn.Linear(num_classes * 32, num_classes),
        )

    def forward(self, x):
        dim1 = self.dim1_conv(x)
        x_transpose = x.transpose(1, 2)
        dim2 = self.dim2_conv(x_transpose)
        out = self.concat_linear(dim1, dim2)


class ClassificationHead(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ClassificationHead, self).__init__()

        # Define the convolution layers for each dimension
        self.conv1d_dim1 = nn.Conv1d(input_size, hidden_size, kernel_size=1)
        self.conv1d_dim2 = nn.Conv1d(input_size, hidden_size, kernel_size=1)

        # Define the linear layer for classification
        self.linear = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        # Apply convolution on the first dimension
        conv_out_dim1 = self.conv1d_dim1(x)

        # Apply convolution on the second dimension
        conv_out_dim2 = []
        for i in range(x.size(1)):
            conv_out_dim2.append(self.conv1d_dim2(x[:, i, :].unsqueeze(1)))
        conv_out_dim2 = torch.cat(conv_out_dim2, dim=1)

        # Concatenate the convolution outputs
        conv_out = torch.cat([conv_out_dim1, conv_out_dim2], dim=1)

        # Apply linear layer for classification
        output = self.linear(conv_out)

        return output


if __name__ == "__main__":

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    # head = ConvolutionalHead(in_channels=4096, num_classes=2)
    # head = BilinearConvHead(input_shape=(4096, 99), num_classes=2)
    head = ClassificationHead(input_size=4096, hidden_size=128, output_size=2)
    x = torch.rand((8, 4096, 99))
    params = count_parameters(head)
    print(f"num of params: {params}")
    y = head(x)
    pass
