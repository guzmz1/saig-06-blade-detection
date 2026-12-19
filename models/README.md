# 本地离线模型说明

本项目完全本地离线运行，不调用任何外部云端视觉 API。请确保本目录包含以下模型权重文件：

1. **YOLOv11n (`yolo11n.pt`)**
   - 来源：Ultralytics YOLOv11 官方开源权重
   - 仓库：<https://github.com/ultralytics/ultralytics>
   - 许可证：AGPL-3.0 / Enterprise
   - 作用：第一阶段高速目标候选提议（检测 `knife`、`scissors`、`umbrella`、`baseball bat`、`person` 等目标及手持上下文，CPU 单帧 ~35ms）。

2. **OpenCLIP ViT-B/32 (`vit_b_32_local.pt`)**
   - 来源：OpenAI CLIP / OpenCLIP 官方开源权重 (`ViT-B-32`, `openai`)
   - 仓库：<https://github.com/mlfoundations/open_clip>
   - 论文：Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021
   - 许可证：MIT
   - 作用：第二阶段局部裁剪细粒度语义二次复核，区分长刀/菜刀/砍刀/匕首与常见长条形易误报物品（雨伞、自拍杆、长面包/法棍、折扇/团扇、木棍等），文本特征启动时离线预编码缓存至 `clip_text_cache.pt`，CPU 单次图像编码 ~30ms。
