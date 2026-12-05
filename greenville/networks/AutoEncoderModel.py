import math

from torch import nn


def conv_block(in_ch, out_ch, stride=1):
    # GroupNorm (not BatchNorm) so train/eval behaviour is identical and batch size 1 works
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(8, out_ch),
        nn.SiLU(inplace=True),
    )


class AutoEncoder(nn.Module):
    """Fully convolutional autoencoder for RGB frames.

    Default: (N, 3, 160, 360) -> latent (N, 8 * 10 * 23) -> (N, 3, 160, 360) in [0, 1].
    """

    def __init__(self, input_size=(160, 360), channels=(32, 64, 128, 256), latent_channels=8, input_channels=3):
        super().__init__()

        # Spatial size after each stride-2 conv (ceil because of padding=1)
        sizes = [tuple(input_size)]
        for _ in channels:
            h, w = sizes[-1]
            sizes.append((math.ceil(h / 2), math.ceil(w / 2)))
        self.latent_shape = (latent_channels, *sizes[-1])

        # Encoder: strided conv downsamples, second conv refines
        encoder = []
        in_ch = input_channels
        for out_ch in channels:
            encoder += [conv_block(in_ch, out_ch, stride=2), conv_block(out_ch, out_ch)]
            in_ch = out_ch
        self.encoder = nn.Sequential(*encoder)

        # Linear 1x1 bottleneck (no activation so the latent isn't clipped)
        self.to_latent = nn.Conv2d(channels[-1], latent_channels, kernel_size=1)
        self.from_latent = nn.Conv2d(latent_channels, channels[-1], kernel_size=1)

        # Decoder: resize to the exact encoder size, then conv (avoids checkerboard artifacts)
        decoder = []
        rev_channels = list(reversed(channels))
        in_ch = rev_channels[0]
        for i, target_size in enumerate(reversed(sizes[:-1])):
            out_ch = rev_channels[i + 1] if i + 1 < len(rev_channels) else rev_channels[-1]
            decoder += [
                nn.Upsample(size=target_size, mode="bilinear", align_corners=False),
                conv_block(in_ch, out_ch),
                conv_block(out_ch, out_ch),
            ]
            in_ch = out_ch
        self.decoder = nn.Sequential(*decoder)

        self.output_conv = nn.Conv2d(in_ch, input_channels, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def encode(self, img_tensor):
        x = self.encoder(img_tensor)
        return self.to_latent(x).flatten(1)

    def decode(self, encode_input):
        x = encode_input.unflatten(1, self.latent_shape)
        x = self.from_latent(x)
        x = self.decoder(x)
        return self.sigmoid(self.output_conv(x))

    def forward(self, x):
        return self.decode(self.encode(x))
    
        

        
        
     
     
     
        
