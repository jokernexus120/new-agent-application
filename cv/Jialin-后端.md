# 陈佳林 (Jialin Chen)

**高级软件工程师 → AI Agent 开发者**

📧 jokernexus120@outlook.com · 📱 +86 188 1396 1826

---

## 个人总结

拥有 7 年工作经验的高级软件工程师，专注于大语言模型（LLM）应用开发和 Java 后端系统。在埃哲森（Accenture）工作期间，我负责 **WebCat** 的端到端生产交付。该平台是一个基于 LangGraph 计划–执行（Plan–Execute）多智能体架构、RAG（检索增强生成）、ReAct 工具调用以及人机协同（human-in-the-loop）升级机制构建的智能客户服务系统，并与 Spring Boot / Kafka / Redis 后端完全集成。我连接了 Python AI 层与 Java 编排层，同时负责智能体设计以及两层之间的服务集成。

---

## 核心技能

| 领域                 | 技术栈                                                       |
| -------------------- | ------------------------------------------------------------ |
| **AI Agent & LLM**   | Python · FastAPI · LangChain · LangGraph · RAG · Milvus · Chroma · ReAct · Pydantic · DashScope (通义千问) · LangSmith |
| **Java 后端**        | Java · Spring Boot · Spring Cloud · Dubbo · MyBatis Plus · Spring Data JPA |
| **消息队列与中间件** | Kafka · RocketMQ · RabbitMQ · Nacos · Apollo · Zookeeper · Feign |
| **数据存储**         | MySQL · PostgreSQL · Oracle · Redis · MongoDB · Elasticsearch |
| **DevOps 与工具**    | Docker · Jenkins · Nginx · Git · SQL 优化 · Prometheus · 性能测试 |
| **语言能力**         | 普通话（母语） · 粤语（流利） · 英语（CEFR B2 — 熟练进行技术文档阅读/撰写及专业沟通） |

---

## 工作经历

### 埃哲森 (Accenture) — 高级软件工程师
*2023年7月 – 至今 · 广州*

#### WebCat — 智能客服与配置管理平台

*统一的综合平台，将业务配置管理与生产级多智能体（Multi-Agent）AI 客服系统（Python 智能体层 + Java 编排层）相结合。*

**AI Agent 子系统**
- 架构了 LangGraph **计划–执行 (Plan–Execute)** 协同器，负责将任务路由至专属智能体：产品智能体（ReAct + 工具）、政策智能体（RAG）、订单查询智能体、升级智能体（人工接管）及通用对话智能体。
- 基于 Pydantic 结构化输出构建了意图与情绪分析；利用 `ExecutionPlan` 将复合查询拆解为有序的子任务，并具备任务级输入限制、答案充分性校验网关、有限重试机制以及单次回复综合功能。
- 在产品智能体上强化了**工具锚定 (Tool-Grounding)** 机制，在未调用工具时严格阻止幻觉目录数据的输出。
- 实现了**人机协同 (Human-in-the-Loop)** 流水线：由情绪/关键词触发升级机制、实时无缝移交给人工客服、移交后的聊天记录同步、检查点（Checkpoint）重建，以及提取结构化事实以在恢复 AI 对话时还原上下文。
- 通过 **FastAPI** 暴露智能体能力；通过 LangChain 工具和 REST 接口（产品搜索、订单、历史对话）与 Java 服务集成；实现端到端 `trace_id` 透传，并进行 Token/成本追踪以及 LangSmith 可观测性监控。
- 引入 **ToolHarness** 对 Java API 调用进行 3s 超时与熔断保护， recovery 60s，将因下游未启动导致的 54.5s 超时失败收敛为 3s 内快速兜底；整体 AgentHarness 总超时 15s，支撑 **QPS=5、日活 10 万** 的流量规模。
- 利用 Prometheus + `/metrics` 暴露全链路指标，实现请求耗时、工具调用成功率、熔断器状态的实时可观测性。

**Java 编排层**
- 构建了 Spring Boot 网关（`/chat` 及return-to-ai）、基于 Redis 的会话状态机，以及用于消息和系统事件的 Kafka 消费者。
- 设计了 Python AI 层与 Java 后端之间的跨服务 API 契约、身份验证、分布式链路追踪、超时/重试策略以及优雅降级机制。

**配置管理**
- 主导了作为平台底座的配置管理服务的架构设计与核心功能开发。

**技术栈:** Java · Spring Boot · MySQL · PostgreSQL · Redis · Kafka · Python · FastAPI · LangGraph · LangChain · Milvus · DashScope (Qwen) · LangSmith · Pydantic · Prometheus

---

#### Miles Plus — 会员权益管理系统
*2024年2月 – 2025年7月*

- 设计并开发了支持高并发权益查询的权益管理与报表模块。
- 优化了 SQL 查询与索引，将核心 API 响应时间降低了 **30%**；引入 Redis 热点缓存后，数据库 QPS 下降约 **40%**，缓存命中率达到 **85%**。
- 参与了数据库表结构设计与技术方案选型。

**技术栈:** Java · Spring Boot · MySQL · Redis · Spring Data JPA · Jenkins

---

#### AP 2.0 — 巴士跨境客运系统 (大湾区 → 香港机场)
*2023年7月 – 2024年1月*

- 开发并维护跨境客运线路的票务预订服务。
- 参与了需求分析与技术方案设计。

**技术栈:** Java · Spring Boot · MySQL · Redis · Spring Data JPA · Jenkins

---

### SHEIN (希音) — Java 工程师
*2021年7月 – 2023年7月 · 广州*

#### 质检系统 (数码印花 B端)
*2022年7月 – 2023年7月*

- 构建了端到端的质检系统，涵盖样品留样、质检工作流及结果处理。
- 通过索引优化、批量写入与缓存策略，将批量质检 API 的吞吐量提升了 **50%**，单次批量处理耗时降低约 **40%**。
- 负责系统性能监控与持续优化。

**技术栈:** Java · Spring Boot · MyBatis Plus · MySQL · Redis · RabbitMQ · Elasticsearch · Apollo

#### 数码印花供应商流程系统
*2021年10月 – 2022年6月*

- 开发了用于数码印花供应商工作流核心业务模块。
- 解决慢 SQL 查询问题；通过优化查询计划和添加针对性索引提升了 API 响应速度。

**技术栈:** Java · Spring Boot · MyBatis Plus · MySQL · Redis · RabbitMQ · Elasticsearch

#### 供应商门户 — S级棉花溯源项目
*2021年8月 – 2021年10月*

- 参与面料供应商工作流管理中的棉花溯源功能开发。

**技术栈:** Java · Spring Boot · MyBatis Plus · MySQL · Redis · RabbitMQ · Feign

---

### 龙腾出行 (DragonPass) — 软件工程师
*2020年7月 – 2021年7月 · 广州*

#### 俄罗斯联邦储蓄银行 (Sberbank Russia) — 机场贵宾室权益
*2021年5月 – 2021年7月*

- 根据俄罗斯联邦储蓄银行的信用卡等级与奖励逻辑，开发了贵宾室权益服务；负责用户信息、产品及详情模块。

**技术栈:** Java · Spring Boot · MyBatis Plus · MySQL · Redis · Oracle · Feign · Freemarker · iText

#### 国际业务后台管理系统
*2021年1月 – 2021年4月*

- 构建了统一的后端管理系统，使运营团队能够直接配置服务，减少了约 **30%** 的重复开发工作，平均需求上线周期从 **5 天缩短至 2 天**。

**技术栈:** Java · Spring Boot · MyBatis Plus · MySQL · Redis · Feign · Vue

#### 维萨亚太 (Visa Asia Pacific) — 机场出行伴侣 App
*2020年10月 – 2020年12月*

- 开发了贵宾室服务、网约车、快速安检、餐饮及航班订阅等后端服务；负责首页内容与航班模块。

**技术栈:** Java · Spring Boot · MyBatis Plus · MySQL · Redis · RocketMQ · Feign

#### 龙腾出行全球版 App 后端
*2020年7月 – 2020年9月*

- 开发了旅行 App（贵宾室、网约车、快速安检、餐饮）的后端服务。

**技术栈:** Java · Spring Boot · Hibernate · MyBatis Plus · Oracle · Redis · RocketMQ · Apollo

---

### 电讯盈科企业方案 (PCCW Solutions) — Java 工程师
*2018年7月 – 2020年5月 · 香港 / 广州*

#### Nowplay 视频平台
*2020年1月 – 2020年5月*

- 开发了页面管理与门户查询系统；参与了架构设计讨论。

**技术栈:** Java · Spring Boot · Spring Cloud · MySQL · MyBatis Plus · Freemarker · Eureka · Ribbon · MongoDB · RabbitMQ

#### HKT BES CRM 系统
*2018年12月 – 2019年12月*

- 构建了订单管理和客户管理模块，用于端到端电信零售订单处理（从订单下单到服务激活）。

**技术栈:** DigitalStudio · JetMQ · Oracle · Redis · Maven · Git

#### QuickPay — 统一支付系统
*2018年9月 – 2018年11月*

- 开发了交易管理模块，集成了第三方支付网关，并利用 RocketMQ 保证跨系统数据一致性。
- 将商户支付参数缓存在 Redis 集群中，数据库查询量减少约 **60%**；通过 Dubbo 实现了跨服务通信，支付回调成功率达到 **99.9%**。

**技术栈:** MySQL · Redis · RocketMQ · Spring Cloud Alibaba · Dubbo · Zookeeper · MyBatis · Freemarker

---

## 教育背景

**电气工程及其自动化 — 学士学位**
广东技术师范大学 · 2018年6月毕业
