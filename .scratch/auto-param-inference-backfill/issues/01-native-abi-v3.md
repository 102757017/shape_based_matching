# 01：原生 ABI 升至 v3 并完成门面对齐

**What to build:** 计划中的 C# 应用调用 `steger_match.dll` 时，能读到带新增字段的模板信息；Python 门面与 C 兼容工具与同一版本对齐；现有 `sbm_*` ABI 一字不变。本切片只做基础设施（expand），不改动任何自动推导或匹配的数值行为，训练与匹配结果与改动前逐项一致。

**Blocked by:** 无

**Status:** done

- [x] 原生 ABI 版本号升到 v3，Python 门面对应的版本常量同步；版本不匹配时仍能正确拦截旧 DLL。
- [x] 模板信息结构体在末尾追加：搜索侧最小对比度实际值、模板侧最小对比度是否自动的标志、最短边缘段是否自动的标志；前面已有字段的偏移保持不变。
- [x] 模板创建结构体中的搜索侧最小对比度字段保留但标记为废弃，不再参与匹配；新增对应字段到匹配参数结构体，0 表示自动。
- [x] Python 门面的 ctypes 结构体布局、自动参数报告字典、落盘清单的 `auto` 段同步包含新增字段；加载模板仍按原始训练参数确定性重训，`auto` 段只作人工参考。
- [x] 三个契约测试与 C 兼容工具全过；新增字段的存在性与取值断言（自动项 > 0、关闭鲁棒自检时鲁棒分为未计算哨兵）。
- [x] `sbm_*` 系列的导出名、结构体布局、调用约定完全未改，旧门面契约测试与 C 兼容工具通过。


**实施记录 (commit 826367d):** 已实现：SM_C_API_VERSION=3；SmcTplInfo 末尾追加 search_min_contrast/min_contrast_auto/min_edge_len_auto（前面字段偏移不变）；SmcTplParams.search_min_contrast 保留废弃；SmcMatchParams 末尾新增 search_min_contrast(0=自动)；Python 门面 ctypes 布局/信息字典/清单 auto 段同步；三个契约测试与 C 兼容工具全过；sbm_* 布局未动。
