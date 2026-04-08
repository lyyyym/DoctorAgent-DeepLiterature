# DoctorAgent DeepLiterature Inference

这是一个面向推理阶段的融合项目：

- 使用 `DoctorAgent-RL-main` 最终产出的 `doctoragent`
- 使用 DeepLiterature 风格的多 agent 编排框架
- 不包含 RL 训练、中间 checkpoint、SFT / LoRA 训练过程

## 当前实现的 Agent 架构

系统现在已经按下面的结构落地：

1. `Orchestrator`
   - 只负责状态机、路由、轮次预算和终止条件
   - 不直接输出医学结论

2. `DiagnosticInterviewAgent`
   - 底层使用 `doctoragent`
   - 负责诊断导向问诊、病史补全、红旗征象探查、候选诊断线索生成

3. `EvidenceRetrievalAgent`
   - 负责指南优先的证据检索
   - 当前聚合 `PubMed` 和可选 `SerpAPI`

4. `ClinicalReasoningAgent`
   - 负责结构化鉴别诊断、排序、检查建议、初步处理建议

5. `SafetyEscalationAgent`
   - 负责急危重症识别、信息不足判断、是否需要急诊 / 转人工

6. `CommunicationDocumentationAgent`
   - 负责患者说明、医生摘要、证据引用和最终展示文本

## doctoragent 的准确定位

`doctoragent` 在本项目里不是最终定稿医生，也不是普通表单式 intake bot。

它被定位为：

`Diagnostic Interview Agent`

也就是：

- 擅长多轮追问
- 擅长在有限轮次内做信息增益最大化
- 能产生候选诊断线索
- 但不直接承担最终结构化临床推理和最终安全放行

## 主流程

1. 用户输入症状
2. `DiagnosticInterviewAgent` 调用 `doctoragent` 做诊断导向问诊
3. 当信息足够或轮次用尽时，进入 `EvidenceRetrievalAgent`
4. `ClinicalReasoningAgent` 输出结构化鉴别诊断和建议
5. `SafetyEscalationAgent` 做最终安全审查
6. `CommunicationDocumentationAgent` 生成患者说明、医生摘要和证据引用

## 当前输出内容

当前界面会展示：

- 问诊结果
- 证据摘要
- 临床推理
- 安全审查
- 沟通与文书
- Agent Trace

## 快速启动

```powershell
cd D:\BaiduNetdiskDownload\AI\融合思路\DoctorAgent-DeepLiterature-Inference
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

编辑 `.env`：

```env
DOCTOR_AGENT_MODEL_PATH=D:/models/doctoragent
DOCTOR_AGENT_DEVICE=auto

COORDINATOR_AGENT_API_URL=https://your-openai-compatible-endpoint
COORDINATOR_AGENT_API_KEY=your_key
COORDINATOR_AGENT_API_MODEL=your_model

SERPAPI_API_KEY=your_serpapi_key
```

启动：

```powershell
streamlit run app.py
```

## 配置说明

- `doctor_agent.backend=transformers-local`
  - 直接加载本地最终 `doctoragent`
- `doctor_agent.backend=openai-compatible`
  - 如果你已经把 `doctoragent` 部署成兼容 OpenAI 的服务，也可以走 API
- `coordinator_agent.backend=openai-compatible`
  - 建议给证据规划、临床推理、安全审查和文书使用更强的通用模型

## 说明

- 当前项目不会自动下载模型权重
- 当前目标是推理增强，不是训练复现
- 如果 coordinator 类模型未配置，系统会退回 deterministic fallback，但最终效果会明显弱于配置强模型后的版本
