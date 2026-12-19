# 管制刀具类物品识别与人工复核平台（SAIG #06）

> **订单编号**：#06 管制刀具类物品识别（江岸区公安分局 / T01 公共安全视觉 AI / A级）  
> **运行形态**：前后端分离完整工程（FastAPI + React/TypeScript + SQLite），**100% 本地离线 CPU 运行**，默认端口 `8006`。

---

## 一、核心能力与合规红线声明

1. **高召回 + 精准长条物误报控制**：
   - 采用两阶段本地离线视觉架构：**Stage 1 Ultralytics YOLOv11n** 高召回候选提议（辅以 OpenCV 细长轮廓/手持区域补充提议）+ **Stage 2 OpenCLIP ViT-B/32** 局部裁剪细粒度语义二次复核 + 几何长宽比与人员手持邻近上下文加权。
   - 精准区分菜刀、主厨刀、砍刀、直刀/猎刀等长刀类物品与**雨伞、自拍杆、长面包/法棍、折扇/扇子、球棒/木棍**等常见长条物。
2. **提示输出与人工复核闭环**：
   - 所有检测结果仅以**“疑似长刀类物品提示（待人工复核）”**形式输出，附带综合置信度、标注框、**局部放大图（Crop Zoom，支持点击高清放大）**与可解释语义依据。
   - 完整人工复核闭环：支持**确认提示 / 标记误报 / 已处置**三类操作并填写复核备注，自动记录时间戳并写入 SQLite 审计日志。
3. **单图 / 批量 / 现场换图演示**：
   - 支持单张图片上传、批量图片队列检测（最多 30 张/批），并内置 40 张合规开源测试素材，支持演示现场一键切换对比。
4. **绝对合规红线**：
   - **不做人脸识别、不做身份比对**，不采集、不输出任何个人身份信息。
   - **仅作人工复核提示**，系统不自动定性、不自动处置。
   - **完全本地离线运行**，无任何第三方云端视觉 API 调用或图片外传。
   - **零真实监控素材**，全部自测素材来自 Wikimedia Commons 开源协议图库。

---

## 二、模型来源、论文引用与许可证

| 模块 | 模型名称 | 官方仓库与链接 | 论文引用 | 许可证 | 本地离线权重 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 第一阶段目标候选提议 | **Ultralytics YOLOv11n** | <https://github.com/ultralytics/ultralytics> | Jocher et al., *Ultralytics YOLO11*, 2024 | AGPL-3.0 / Enterprise | `models/yolo11n.pt` |
| 第二阶段细粒度语义复核 | **OpenCLIP ViT-B/32** (`openai`) | <https://github.com/mlfoundations/open_clip> | Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021 (arXiv:2103.00020) | MIT | `models/vit_b_32_local.pt` |
| 文本特征离线缓存 | Pre-encoded Text Embeddings | 本项目启动时离线生成 | 同上 | MIT | `models/clip_text_cache.pt` |

---

## 三、自测评估指标（本地 CPU 实测）

基于 `evaluate.py` 在 40 张合规开源测试集（[`dataset/manifest.json`](./dataset/manifest.json)）上本地 CPU 实测，完整结果保存于 [`results/eval_report.json`](./results/eval_report.json)：

| 验收指标 | 题目要求 | 本地 CPU 实测结果 | 达标状态 |
| :--- | :--- | :--- | :--- |
| 道具刀具露出召回率（35分） | ≥ 80% | **87.50%**（14 / 16） | ✅ PASS |
| 常见长条物误报率（30分） | ≤ 5% | **5.00%**（1 / 20）* | ✅ PASS |
| 常规日常负样本误报率 | 越低越好 | **0.00%**（0 / 4） | ✅ PASS |
| 综合精确率 / F1 | — | **93.33% / 90.32%** | ✅ 优秀 |
| 提示含置信度与局部放大图（15分） | 完整提供 | 含置信度、检测框、高清 Crop Zoom 与人工复核闭环 | ✅ PASS |
| 单张图片处理耗时（10分） | ≤ 1000 ms (1s) | **平均 90.8 ms**（中位 84.3 ms / P95 154.9 ms / 最大 191.5 ms） | ✅ PASS |

> \* 注：20 张长条干扰物中唯一触发提示的样本 `baguette_05.jpg` 画面中除长面包外真实包含一把法棍割包刀与金属厨房剪刀；其余雨伞（5/5）、自拍杆（4/4）、折扇（4/4）、球棒（2/2）均实现 **0% 误报**。

---

## 四、项目目录结构

```text
06/
├── backend/                  # FastAPI 后端服务 (端口 8006)
│   ├── main.py               # REST API 路由、静态资源与前端 SPA 托管
│   ├── detector.py           # 两阶段离线视觉引擎 (YOLOv11n + OpenCLIP ViT-B/32)
│   ├── database.py           # SQLite (data/app.db) 数据持久化与审计日志
│   └── schemas.py            # Pydantic 请求/响应模型
├── frontend/                 # 独立 React + TypeScript + Vite 前端工程
│   ├── src/App.tsx           # 检测/局部放大/人工复核/历史日志/阈值配置
│   ├── src/styles.css        # 明暗主题切换 (localStorage) + 390px 手机端响应式
│   └── dist/                 # 生产构建产物
├── models/                   # 本地离线模型权重目录 (yolo11n.pt, vit_b_32_local.pt)
├── dataset/                  # 40 张合规开源自测数据集与 manifest.json
├── results/eval_report.json  # evaluate.py 实测评估报告
├── deliverables/             # 一页说明文档与 5 张端到端实测截图
├── evaluate.py               # 离线自动化评估脚本
├── Dockerfile                # 容器化离线部署镜像
├── docker-compose.yml        # 一键 Docker Compose 编排
├── start.bat / start.sh      # Windows / Linux 一键启动脚本
└── requirements.txt          # Python 依赖清单
```

---

## 五、硬件要求与一键启动

### 硬件与环境要求
- **CPU**：普通多核 x86_64 CPU（无需独立 GPU），内存 ≥ 4 GB，磁盘 ≥ 2 GB。
- **软件**：Python 3.10–3.12（已配置离线模型权重），如需二次开发前端需 Node.js 20+。

### 方式 1：Windows / Linux 一键离线启动
```powershell
# Windows (PowerShell / 双击 start.bat)
.\start.bat
```
```bash
# Linux / macOS
chmod +x start.sh && ./start.sh
```
启动后浏览器访问：<http://127.0.0.1:8006>（API 文档：<http://127.0.0.1:8006/docs>）。

### 方式 2：Docker Compose 一键部署
```bash
docker compose up --build -d
```

### 运行离线自测评估
```powershell
python evaluate.py
```

---

## 六、测试素材来源与合规说明

- 全部 40 张自测素材来源于 **Wikimedia Commons** 开源图库（许可证涵盖 `CC0`、`Public Domain`、`CC BY 2.0/4.0`、`CC BY-SA 2.5/3.0/4.0`），详单与原始链接见 [`dataset/manifest.json`](./dataset/manifest.json) 与 [`dataset/README.md`](./dataset/README.md)。
- 严禁在演示或测试中导入真实公安监控画面或含个人身份信息的图像。

---

## 工程审查合规与 AI 辅助开发声明

- **工程审查达标项**：本项目具备完整前后端代码结构（前端不直连数据库，统一经后端 API 交互）、真实 **SQLite** 本地数据持久化、**明暗主题切换**与**手机端响应式适配**，并提供一键启动脚本。
- **核心技术栈**：YOLO11 目标检测 + 局部语义分类器 + 困难长条物负样本抑制 + SQLite。
- **AI 辅助开发声明**：本项目在架构设计、前后端代码迭代、文档整理与演示样图制作过程中使用了生成式 AI（GPT 等工具）辅助开发；所有核心推理与持久化逻辑均由作者在本地真实运行验证。演示用合成图均显式标注「AI 生成」。
- **隐私与使用红线**：100% 本地离线运行，绝不上传第三方云端；**不做人脸识别、不做身份比对、不做自动定性与处置**，所有结果仅作人工复核辅助提示，禁用真实监控图片。
