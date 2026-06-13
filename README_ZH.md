<h1 align="center">MineIntel：统一搜索，赋能行动</h1>

<div align="center">
  <a href="./README.md"><img src="https://img.shields.io/badge/English-README-pink.svg" alt="English"/></a>
  <a href="./README_ZH.md"><img src="https://img.shields.io/badge/Chinese-README_ZH-red.svg" alt="Chinese"/></a>
</div>

MineIntel（矿小智，CUMT AI 智能搜索）是一个轻量级、解耦且高度可扩展的 **Agent 基础设施**。通过整合 Agent 拓扑结构、多维度记忆系统和动态工具调度，提供既易于使用又具备工业级灵活性的基础生态系统。

## 核心功能

### 🛠️ MineIntel-Toolkit

高质量工具包，包含多源 **搜索** 工具与安全的 **操作** 工具，并支持基于 MCP 的可扩展工具定制。

**搜索工具** —— 多源、多领域搜索引擎：

- **网络搜索** —— Google Search、智谱 AI Search、Web Content Parser
- **GitHub 搜索** —— 仓库、代码、用户、Issue 和 PR
- **学术搜索** —— Google Scholar、arXiv 最新论文
- **地理信息搜索** —— 高德地图 API：路线规划、地理编码、POI 搜索
- **Bilibili 视频搜索**
- **豆瓣搜索** —— 电影、图书、评论
- **12306 列车信息查询**
- **微信公众号文章搜索**
- **本地语义搜索 (RAG)** —— 支持 PDF、TXT、MD、DOCX
- **SAI Memos 知识库搜索**

**操作工具** —— 安全的环境交互：

- **浏览器自动化** —— 基于 Playwright 的网页导航、交互与内容提取
- **文件系统操作** —— 创建、读取、写入、删除（支持 CSV/PDF/JSON）
- **Python 代码执行** —— IPython 后端，状态持久化、结果捕获
- **终端命令执行** —— 超时控制与输出捕获
- **基础工具包** —— 日期/时间、UUID、随机数等实用工具

### 🌏 Agent 宇宙

可插拔的 **Agent 架构**，支持针对不同任务的多种 Agent 拓扑，包含多智能体协作系统，设有专门角色（编排者、领域分析师、前沿技术搜索者、矿业应用搜索者、综合者）。

### 🧠 长期记忆

可插拔的 **长期记忆系统**，在跨会话时维护对话上下文。顺序记忆架构使 Agent 能够通过持久化存储记住并推理长期交互。

### 💻 CLI 后端服务

提供 **CLI** 后端模式，支持灵活部署 —— 一键零配置快速启动，同时支持开源开发者深度定制。

## 开发与使用

- [DEV_SETUP](./docs/DEV_SETUP.md) —— 开发者设置与使用指南
- [DEV_ARCHITECTURE](./docs/DEV_ARCHITECTURE.md) —— Agent 系统设计与整体架构
