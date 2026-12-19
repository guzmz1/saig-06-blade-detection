# 合规自测数据集说明 (`dataset/`)

## 合规声明
- 本数据集 **不包含任何真实监控画面、真实涉案图片或个人人脸身份信息**。
- 全部 40 张测试图片均来自 **Wikimedia Commons** 开源协议图库（CC0 / Public Domain / CC BY / CC BY-SA），每张图片的原始页面链接与开源许可证均完整记录在 [`manifest.json`](./manifest.json) 中。

## 样本分布
1. **道具/刀具正样本 (`positive/`, 16 张)**
   - 长厨刀/主厨刀 (`chef_knife`, 4 张)
   - 菜刀/剁骨刀 (`cleaver`, 3 张)
   - 直刀/猎刀 (`hunting_knife`, 3 张)
   - 砍刀/长刃 (`machete`, 3 张)
   - 匕首/道具长刃 (`dagger_sword`, 3 张)
2. **常见长条物误报控制负样本 (`negative_confusers/`, 20 张)**
   - 雨伞 (`umbrella`, 5 张)
   - 自拍杆 (`selfie_stick`, 4 张)
   - 长面包/法棍 (`baguette`, 5 张)
   - 折扇/扇子 (`folding_fan`, 4 张)
   - 球棒/木棍 (`bat_stick`, 2 张)
3. **常规日常负样本 (`negative_normal/`, 4 张)**
   - 日常街道/背包/水瓶 (`normal_scene`, 4 张)
