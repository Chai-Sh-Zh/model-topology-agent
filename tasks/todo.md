# ViT 图像分类开发与验收

- [x] 调研并确认方案。多代理分别核对项目、BBuf 技能、模型配置、权重头和 Transformers 参考实现。
- [x] 固定 Hugging Face 提交并实现 safetensors 头部受限 Range 读取，覆盖错误和不完整响应。核对 200 个张量及 86,567,656 个参数。
- [x] 增加标准 ViT 图像分类适配器和分层构图。真实配置生成 38 张图，覆盖 patch/CLS/位置嵌入、12 个层实例、Q/K/V、MLP、两条残差、最终 LayerNorm 与分类 logits。
- [x] 将 ViT 接入 CLI、pipeline 和 BBuf 可选查询。固定 SHA 与 `main` 均已生成 HTML 和审计 JSON。目标模型 BBuf 状态为 `no_match`，不影响主图。
- [x] 增加离线 HTML 交互和检查器。模块总览、编码层选择、算子下钻、返回及键盘操作已验证。
- [x] 完成安全、结构和负例测试。脚本内 JSON 的 `<` 转成 `\u003c`，防止 `</script>` 截断。
- [x] 独立运行时验证。随机权重的离线 CPU 前向检查 200 个参数张量、38 图、437 节点形状、447 条边和 24 次残差计算。该验证不覆盖预训练准确率。
- [x] Chrome 离线浏览器检查 38 张图。无外部请求、JavaScript 错误、节点重叠、文本溢出、非端点连线命中或箭头问题。
- [x] 更新 README 与验收报告，保留实际限制和产物位置。

完整命令、环境和 audit SHA-256 记录在 [VALIDATION_REPORT.md](../VALIDATION_REPORT.md)。最终生成文件位于 `out/`。此工作未提交或推送仓库。
