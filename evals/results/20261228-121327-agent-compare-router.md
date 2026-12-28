
## 路由

准确率 0.938（81 题）

| 期望→实际 | 题数 |
|---|---|
| aftersales→aftersales | 8 |
| aftersales→product_qa | 1 |
| out_of_scope→out_of_scope | 4 |
| out_of_scope→product_qa | 1 |
| product_qa→aftersales | 2 |
| product_qa→out_of_scope | 1 |
| product_qa→product_qa | 64 |

路由错误：
- X2 支持 FLAC 格式吗？（期望 product_qa，实际 aftersales）
- Pro 耳机丢了怎么找？（期望 product_qa，实际 aftersales）
- 电池不耐用了能免费换吗？（期望 product_qa，实际 out_of_scope）
- 我的 X1 充电盒灯不亮了，怎么办（期望 aftersales，实际 product_qa）
- 帮我写一首关于海的诗（期望 out_of_scope，实际 product_qa）
