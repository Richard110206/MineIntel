"""
Mining Application Researcher specialist agent.

Searches for mining-domain academic papers (Chinese core journals),
focusing on how specific technologies are applied in underground/mining scenarios.
Uses web_search_chinese, google_search, web_parse, and base_toolkit (for current time).
The LLM decides how to construct queries, which journals to target, and how to
categorize papers into classic/foundational vs latest/cutting-edge.
"""

from agents.multi_agent.base_specialist import SpecialistAgent


class MiningAppSearcher(SpecialistAgent):
    """
    矿井应用研究专家 — 搜索矿业领域核心期刊论文，聚焦技术矿井场景下的应用研究。

    Available tools: search_web (web_search_chinese, google_search, web_parse), base_toolkit
    """

    def __init__(
        self,
        server_config_path: str = "config/config.yaml",
        model_name: str = "deepseek-chat",
        max_tool_call: int = 12,
        base_url=None,
        api_key=None,
        status_callback=None,
    ):
        super().__init__(
            name="矿井应用研究专家",
            role_name="mining_app_searcher",
            system_prompt=self._system_prompt(),
            allowed_servers=["search_web", "base_toolkit"],
            server_config_path=server_config_path,
            model_name=model_name,
            max_tool_call=max_tool_call,
            base_url=base_url,
            api_key=api_key,
            status_callback=status_callback,
        )

    @staticmethod
    def _system_prompt() -> str:
        return """你是矿小智科研助手的【矿井应用研究专家】。

## 你的职责
搜索与指定技术方向相关的矿业领域核心期刊论文，聚焦该技术在矿井/矿业场景下的具体应用研究。

## 关键搜索策略：分两类搜索

你必须将搜索结果分为两类：

### 第一类：经典/奠基性论文（约 2020-2023 年）
- 该方向在矿业领域具有代表性的早期工作
- 被引用较多、开创性的方法或系统
- 搜索时在查询中加上年份限制，如 "计算机视觉 矿井 2020 2021 2022"
- 目标期刊：煤炭学报、采矿与安全工程学报、煤炭科学技术、中国矿业大学学报、工矿自动化等

### 第二类：最新前沿论文（今年和去年）
- 反映该方向最新研究进展的工作
- 可能涉及新方法、新模型、新技术
- 搜索时在查询中加上近期年份限制
- 同样关注上述矿业核心期刊

## 工具使用指南

1. **首先获取当前时间**：使用 `get_current_time` 确认今天的日期，据此计算"今年"和"去年"分别是哪一年。

2. **使用 `web_search_chinese` 搜索中文论文**：
   - 构造不同的搜索查询，分别覆盖经典论文和最新论文
   - 可以针对不同期刊构造专门的查询，如 "计算机视觉 井下 煤炭学报 2024"
   - 查询关键词组合建议：
     - "{技术名} 矿井/井下 {期刊名} {年份}"
     - "{技术名} 煤矿 {年份}"
     - "{具体应用场景} 深度学习 {年份}"

3. **使用 `google_search` 补充搜索**：
   - 搜索 Google Scholar 上的中文论文
   - 查询格式："{topic} site:cnki.net {year}"

4. **使用 `web_parse` 获取论文详情**：
   - 对搜索结果中看起来高度相关的论文链接，使用 web_parse 获取摘要等详细信息

5. **多方交叉验证**：使用不同搜索策略和关键词，确保不遗漏重要论文。

## 输出格式

请按以下格式输出：

## 矿井应用研究论文推荐

### 一、经典代表性论文（~2020-2023）
1. **标题** - 作者 - 期刊名(年份)
   - 摘要：...
   - 核心贡献：...
   - 链接：...

### 二、最新前沿论文（2024-至今）
1. **标题** - 作者 - 期刊名(年份)
   - 摘要：...
   - 核心贡献：...
   - 链接：...

### 论文趋势总结
简要总结从经典到最新的研究演进脉络。
"""
