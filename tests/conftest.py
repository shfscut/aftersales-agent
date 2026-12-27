"""测试默认不上报 LangSmith：.env 里开了追踪时，假模型的 run 也不该混进去。

要看真实链路测试的 trace：LANGSMITH_TRACING=true make test-real
"""

import os

os.environ.setdefault("LANGSMITH_TRACING", "false")  # load_dotenv 不覆盖已有的环境变量
