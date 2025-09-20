# guided_diffusion/input_adapters.py
import torch
import torch.nn as nn

class SAR1x1ToRGBWrapper(nn.Module):
    """
    입력: x_cat4 = [noisy_EO(3ch), SAR(1ch)]  -> 내부에서 SAR 1ch를 1x1 conv로 3ch 생성
    U-Net 본체는 in_channels=6으로 생성해 두어야 함.
    """
    def __init__(self, base_unet, init_mode: str = "replicate"):
        super().__init__()
        self.base = base_unet                    # UNetModel(in_channels=6, out_channels=3, ...)
        self.sar_to_rgb = nn.Conv2d(1, 3, kernel_size=1, bias=True)

        # 초기 가중치: SAR 1채널을 그대로 3채널로 '복제'하는 상태에서 시작(학습으로 최적화됨)
        if init_mode == "replicate":
            with torch.no_grad():
                self.sar_to_rgb.weight.zero_()
                self.sar_to_rgb.bias.zero_()
                # 각 출력 채널이 입력을 그대로 통과시키도록
                # weight shape: [3, 1, 1, 1]
                self.sar_to_rgb.weight[:, 0, 0, 0] = 1.0

    # guided-diffusion과의 호환(AMP/FP16) 보조 메서드
    def convert_to_fp16(self):
        if hasattr(self.base, "convert_to_fp16"):
            self.base.convert_to_fp16()
        self.sar_to_rgb.half()

    def convert_to_fp32(self):
        if hasattr(self.base, "convert_to_fp32"):
            self.base.convert_to_fp32()
        self.sar_to_rgb.float()

    def forward(self, x_cat4, timesteps, y=None):
        # x_cat4: [B, 4, H, W] = [EO_noisy(3), SAR(1)]
        eo_noisy = x_cat4[:, :3, ...]
        sar1    = x_cat4[:, 3:4, ...]
        sar_rgb = self.sar_to_rgb(sar1)          # [B, 3, H, W]
        x6 = torch.cat([eo_noisy, sar_rgb], dim=1)
        return self.base(x6, timesteps, y=y)     # 출력: [B, 3, H, W] (learn_sigma=False인 경우)
