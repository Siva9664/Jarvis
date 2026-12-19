# JARVIS — Complete System Architecture & Workflow

Based on your current [JARVIS repository](https://github.com/Siva9664/Jarvis/tree/phase-16-decentralized-foundation) and your original vision, we are building a **decentralized, self-learning, multi-device personal AI ecosystem**.

Every device will have its own intelligence, memory and execution capabilities. All your authorized devices will communicate with each other and work together as one personal assistant.

There is no mandatory central Ubuntu server.

---

# 1. Overall System Architecture

```mermaid
flowchart TD
    U["USER"]
    U --> V["Voice / Text / Application"]

    V --> J["JARVIS Intelligence System"]

    J --> A["Understanding"]
    J --> B["Memory"]
    J --> C["Reasoning"]
    J --> D["Task Planning"]

    A --> R["Decision Engine"]
    B --> R
    C --> R
    D --> R

    R --> S["Security and Permissions"]
    S --> N["Device and Model Router"]

    N --> L["Personal Laptop"]
    N --> P["Mobile Phone"]
    N --> G["GPU Computer"]
    N --> H["Home Devices"]

    L <--> P
    P <--> G
    G <--> H
    H <--> L

    L --> E["Execution Results"]
    P --> E
    G --> E
    H --> E

    E --> F["Result Verification"]
    F --> M["Memory and Learning"]
    F --> O["Response to User"]
    M --> B
```

This represents the complete target architecture. The intelligence system is distributed across participating devices.

## Core principles

- Every device can operate independently.
- Every supported device can have its own local AI model.
- Devices communicate directly with trusted devices.
- Internet connectivity is optional for local operations.
- More powerful devices can handle complex tasks.
- Personal data remains under your control.
- AI improves through verified learning.
- Existing devices continue functioning when another device goes offline.

---

# 2. Decentralized Device Architecture

Each device acts as an independent **JARVIS Node**.

```mermaid
flowchart TD
    subgraph A["Laptop"]
        A1["Local AI Model"]
        A2["Local Memory"]
        A3["Task Executor"]
        A4["JARVIS Node"]
        A4 --- A1
        A4 --- A2
        A4 --- A3
    end

    subgraph B["Mobile Phone"]
        B1["Lightweight AI"]
        B2["Personal Memory"]
        B3["Mobile Controls"]
        B4["JARVIS Node"]
        B4 --- B1
        B4 --- B2
        B4 --- B3
    end

    subgraph C["Powerful Computer"]
        C1["Large AI Model"]
        C2["Model Training"]
        C3["Heavy Processing"]
        C4["JARVIS Node"]
        C4 --- C1
        C4 --- C2
        C4 --- C3
    end

    A4 <-->|Encrypted| B4
    B4 <-->|Encrypted| C4
    C4 <-->|Encrypted| A4
```

### Example device configuration

| Device | Recommended model candidate | Responsibility |
|---|---|---|
| Your i5 laptop, 16 GB RAM | Qwen3 4B | Daily assistance and coding |
| Android mobile | Qwen3 0.6B | Voice, communication and basic tasks |
| GPU computer | Qwen3 8B or larger | Complex reasoning and training |
| Low-end laptop | SmolLM2 360M | Basic commands |
| Home automation device | Lightweight executor | Authorized device control |

These are proposed model assignments. Final selection should depend on measured performance.

---

# 3. Internal Architecture of Every Device

Every full JARVIS installation will contain the following components.

```mermaid
flowchart TD
    UI["Application Interface"]

    UI --> INPUT["Input Processing"]

    INPUT --> AI["Intelligence Runtime"]

    AI <--> MEM["Memory Engine"]
    AI <--> MODEL["Local Model Manager"]
    AI <--> PLAN["Task Planner"]

    PLAN --> POLICY["Permission and Policy Engine"]

    POLICY --> EXEC["Execution Engine"]
    POLICY --> NET["Peer Communication"]

    EXEC --> OS["Operating System"]
    EXEC --> FILE["Files and Applications"]
    EXEC --> BROWSER["Browser and APIs"]

    NET <--> PEER["Other Trusted Devices"]

    EXEC --> VERIFY["Result Verification"]
    PEER --> VERIFY

    VERIFY --> LEARN["Learning Engine"]
    LEARN --> MEM

    VERIFY --> UI
```

## Technology stack

| Layer | Technology | Responsibility |
|---|---|---|
| Frontend | React + TypeScript + Vite | User interface |
| Backend | Python + FastAPI | APIs and orchestration |
| Intelligence | Python | Reasoning and decision-making |
| Local inference | Ollama + llama.cpp | Running local models |
| Model format | GGUF | Quantized model deployment |
| Training | PyTorch + LoRA | Model customization |
| Database | SQLite | Local persistent storage |
| Memory retrieval | FTS5 + Embeddings | Context retrieval |
| Communication | Encrypted peer mesh | Device communication |
| Remote networking | Tailscale | Cross-network connectivity |
| Speech recognition | Faster-Whisper | Voice-to-text |
| Wake word | openWakeWord | Hey Jarvis detection |
| Speech generation | Piper or equivalent | Text-to-speech |
| Native application | Tauri, planned | Desktop and mobile application |

---

# 4. Complete Request Processing Flow

Consider this command.

> **Hey Jarvis, open my AI Club website project on my laptop, check for errors, fix them and run the application.**

The following is the intended end-to-end workflow.

```mermaid
flowchart TD
    A["Receive User Command"]
    A --> B["Convert Speech to Text"]
    B --> C["Understand Intent"]
    C --> D["Retrieve Relevant Memory"]
    D --> E["Identify Project and Device"]
    E --> F["Generate Execution Plan"]

    F --> G{"Device Available?"}

    G -->|No| H["Report Offline or Queue Task"]
    G -->|Yes| I["Check Permissions"]

    I --> J{"Approval Required?"}

    J -->|Yes| K["Request Owner Approval"]
    K -->|Approved| L["Execute Task"]
    K -->|Rejected| X["Stop Task"]
    J -->|No| L

    L --> M["Verify Results"]
    M --> N{"Successful?"}

    N -->|No| O["Analyze Failure"]
    O --> P{"Retry Available?"}
    P -->|Yes| L
    P -->|No| Q["Report Failure"]

    N -->|Yes| R["Update Memory"]
    R --> S["Respond to User"]
```

## Step-by-step execution

| Step | JARVIS operation |
|---|---|
| 1 | Detects the wake word |
| 2 | Converts your voice into text |
| 3 | Understands that you want project maintenance |
| 4 | Retrieves the AI Club project information |
| 5 | Identifies which computer contains the repository |
| 6 | Checks whether that computer is online |
| 7 | Selects a suitable AI model |
| 8 | Creates a task execution plan |
| 9 | Checks permissions and requests necessary approvals |
| 10 | Opens and examines the project |
| 11 | Runs tests and identifies errors |
| 12 | Applies authorized corrections |
| 13 | Runs tests again |
| 14 | Starts the application if successful |
| 15 | Reports the verified results |
| 16 | Stores relevant approved information for future use |

An example successful response would be:

> “Siva, I checked your AI Club project. I found three errors, corrected them and reran the tests successfully. The application is now running on your laptop.”

JARVIS should give this response only after confirming those outcomes.

---

# 5. How Devices Communicate With Each Other

There will be three major connectivity modes.

## Mode 1 — Same Wi-Fi without internet

```mermaid
flowchart TD
    W["Local Wi-Fi Router"]
    W --- A["Laptop"]
    W --- B["Mobile"]
    W --- C["Desktop"]

    A <-->|Direct connection| B
    B <-->|Direct connection| C
    C <-->|Direct connection| A
```

- Automatic local device discovery.
- One-time device pairing.
- Direct encrypted communication.
- Local model execution.
- Authorized file and task sharing.
- No internet required once dependencies and models are available locally.

## Mode 2 — Different networks

```mermaid
flowchart TD
    A["Laptop at Home"]
    B["Mobile at College"]
    C["Computer at AI Lab"]

    A <--> N["Private Network via Tailscale"]
    B <--> N
    C <--> N

    N --> T["Authenticated JARVIS Peers"]
```

For example, you are at college and your laptop is at home.

You say:

> “Jarvis, check whether my timetable scheduler backend is running at home.”

JARVIS can contact the paired home laptop through the private network, request an authorized status check and return the result.

Both devices must be reachable.

## Mode 3 — Completely offline

When no network is available, each device continues operating independently.

| Feature | Offline availability |
|---|---|
| Local AI conversation | Yes |
| Local memory | Yes |
| Local file management | Yes |
| Installed application control | Yes |
| Local coding assistance | Yes |
| Offline voice processing | Planned |
| Remote device access | No |
| Live internet research | No |
| Memory synchronization | After reconnection |

---

# 6. AI Model Architecture

We should use multiple specialized model options through a common intelligence runtime.

```mermaid
flowchart TD
    A["User Request"]
    A --> B["Task Classification"]

    B --> C["Model Router"]

    C --> D["Small Model"]
    C --> E["Medium Model"]
    C --> F["Large Model"]
    C --> G["Fine-tuned JARVIS Model"]

    D --> D1["Simple Commands"]
    E --> E1["Conversation and Coding"]
    F --> F1["Complex Reasoning"]
    G --> G1["Personal Assistant Tasks"]

    D1 --> V["Output Validation"]
    E1 --> V
    F1 --> V
    G1 --> V

    V --> R["Response or Tool Request"]
```

### Model selection strategy

| User request | Preferred model class |
|---|---|
| What is the time? | Small |
| Open VS Code | Small |
| Explain machine learning | Medium |
| Debug my FastAPI project | Medium or large |
| Analyze an entire repository | Large |
| Create a project architecture | Large |
| Remember my preferences | Memory engine |
| Coordinate multiple devices | JARVIS fine-tuned model |

The model router should evaluate available memory, processing capacity, measured accuracy, latency and privacy before selecting a model.

---

# 7. How Local Models Communicate

This is one of the most important parts of your project.

Suppose your mobile has a small model and your laptop has a more powerful model.

```mermaid
sequenceDiagram
    actor User
    participant Mobile
    participant Laptop
    participant Executor

    User->>Mobile: Analyze my Python project
    Mobile->>Mobile: Understand request
    Mobile->>Laptop: Request available capabilities
    Laptop-->>Mobile: Model and project available
    Mobile->>Laptop: Send authorized task
    Laptop->>Laptop: Analyze project
    Laptop->>Executor: Request permitted operations
    Executor-->>Laptop: Return verified results
    Laptop-->>Mobile: Analysis and task results
    Mobile-->>User: Present final response
```

Models communicate through the JARVIS software layer using structured messages.

An illustrative task message would look like this.

```json
{
  "task_id": "task_1024",
  "source_device": "siva-mobile",
  "target_device": "siva-laptop",
  "task_type": "project_analysis",
  "project": "AI_CLUB_WEBSITE",
  "instructions": [
    "Inspect project structure",
    "Run existing tests",
    "Identify errors",
    "Generate report"
  ],
  "permissions": ["project_read", "run_tests"],
  "timeout_seconds": 600
}
```

This is an example of the intended task structure.

**Your existing repository already separates remote AI conversation from remote execution.** Remote chat cannot directly execute tools. Authorized task delegation uses a separate execution path. Automatic conversion of natural-language requests into reliable multi-device workflows is an important next integration step.

---

# 8. Memory Architecture

JARVIS needs to remember you, your preferences, projects, previous tasks and corrections.

```mermaid
flowchart TD
    A["User Interaction"]
    A --> B["Memory Manager"]

    B --> C["Short-term Memory"]
    B --> D["Long-term Memory"]
    B --> E["Project Memory"]
    B --> F["Task History"]

    C --> G["Context Retrieval"]
    D --> G
    E --> G
    F --> G

    G --> H["AI Model"]

    B --> I{"Approved for Sharing?"}
    I -->|Yes| J["Trusted Device Sync"]
    I -->|No| K["Local Storage Only"]
```

## Types of memory

| Memory type | Example |
|---|---|
| Short-term | Current conversation |
| Long-term | Your name is Sivaranjith |
| Personal | You prefer Tamil and English |
| Project | AI Club uses PostgreSQL |
| Device | Your laptop runs EndeavourOS |
| Episodic | Yesterday you worked on JARVIS |
| Procedural | How to start your backend |
| Correction | Updated project configuration |

### Example

You tell JARVIS:

> “Remember that my AI Club website is hosted on my Ubuntu system.”

Later, you ask:

> “Jarvis, check my AI Club server.”

JARVIS retrieves the relevant memory, identifies the paired Ubuntu system and proceeds with an authorized status check.

You should not need to explain the complete project every time.

---

# 9. Self-Learning Architecture

JARVIS will improve through three different mechanisms.

### Level 1 — Immediate learning

When you provide a preference or correction, JARVIS stores it in memory and uses it during subsequent conversations.

### Level 2 — Experience-based learning

JARVIS records approved successful tasks, corrections and failure recovery examples.

### Level 3 — Model fine-tuning

Approved examples are periodically used to improve the model's behavior.

```mermaid
flowchart TD
    A["User Interactions"]
    A --> B["Feedback and Corrections"]

    B --> C["Memory Update"]
    B --> D["Training Candidates"]

    D --> E["Privacy and Quality Validation"]
    E --> F["Approved Dataset"]

    F --> G["LoRA Fine-tuning"]
    G --> H["Model Evaluation"]

    H --> I{"New Model Better?"}

    I -->|No| J["Retain Existing Model"]
    I -->|Yes| K["Quantize and Package"]

    K --> L["Candidate Installation"]
    L --> M["Health Check"]

    M -->|Pass| N["Activate New Model"]
    M -->|Fail| O["Automatic Rollback"]

    N --> A
```

## Current dataset progress

According to the repository's Phase 16 progress report:

| Dataset | Examples |
|---|---:|
| Pilot | 335 |
| Version 1 | 527 |
| Version 2 | 3,015 |
| Version 3 | 5,454 |
| Version 4 proposed target | 15,000 |
| Future proposed target | 50,000+ |

### Current dataset distribution

| Category | Examples |
|---|---:|
| Reasoning and mathematics | 868 |
| Personal memory | 709 |
| Error recovery | 544 |
| Device control | 503 |
| Tool calling | 422 |
| Knowledge retrieval | 422 |
| Research | 413 |
| Assistant conversations | 394 |
| Multi-device operations | 378 |
| Task planning | 347 |
| Coding | 190 |
| General | 164 |
| Security | 100 |
| **Total** | **5,454** |

The current approach is to customize an existing foundation model using LoRA. Training a foundation model from scratch is a separate, substantially more resource-intensive project.

---

# 10. Security and Permission Architecture

Your preferred operating mode is **Balanced Autonomy**.

```mermaid
flowchart TD
    A["Requested Action"]
    A --> B["Identity and Permission Check"]
    B --> C["Risk Classification"]

    C --> D["SAFE"]
    C --> E["CONFIRM"]
    C --> F["CONFIRM PIN"]
    C --> G["BLOCKED"]

    D --> H["Execute"]
    E --> I["Owner Approval"]
    F --> J["Owner Approval and PIN"]
    G --> K["Reject"]

    I -->|Approved| H
    J -->|Verified| H

    H --> L["Audit and Verify"]
```

### Proposed permission behavior

| Operation | Permission |
|---|---|
| Check CPU usage | Automatic |
| Check battery level | Automatic |
| Open an approved application | Automatic |
| Run approved project tests | Automatic |
| Modify source code | Confirmation based on policy |
| Install software | Confirmation |
| Send external messages | Confirmation |
| Delete important files | PIN confirmation |
| Access sensitive information | Restricted |
| Bypass security policies | Blocked |

Additional protections include trusted-device pairing, device revocation, encrypted communication, operation approval and emergency stop.

---

# 11. Voice Assistant Architecture

The planned voice interaction pipeline will work locally.

```mermaid
flowchart TD
    A["Microphone"]
    A --> B["Hey Jarvis Detection"]
    B --> C["Voice Activity Detection"]
    C --> D["Speech Recognition"]
    D --> E["Language Detection"]

    E --> F["English"]
    E --> G["Tamil"]
    E --> H["Tanglish"]

    F --> I["JARVIS Intelligence"]
    G --> I
    H --> I

    I --> J["Response Generation"]
    J --> K["Text to Speech"]
    K --> L["Speaker"]
```

You should eventually be able to communicate naturally.

**English**

> Hey Jarvis, open my timetable scheduler and run the backend.

**Tamil**

> ஜார்விஸ், என்னுடைய லேப்டாப்பில் உள்ள புராஜெக்டை திறந்து விடு.

**Tanglish**

> Jarvis, en laptop la irukura AI Club project ah open panni errors check pannu.

The complete multilingual voice experience still requires implementation and real-world testing.

---

# 12. Repository-Level Architecture

These are the major components of your current repository.

| Directory | Responsibility |
|---|---|
| `agent/` | Device agent and local execution |
| `agent/jarvis_agent/node.py` | Independent JARVIS node |
| `backend/` | Optional central hub |
| `mesh/` | Peer-to-peer communication |
| `security/` | Identity, pairing and trust |
| `intelligence/` | AI runtime and reasoning |
| `intelligence/runtime.py` | Model management and routing |
| `intelligence/learning.py` | Learning and knowledge management |
| `model_lab/` | Training, evaluation and model export |
| `model_lab/cycle.py` | Learning and training cycle |
| `shared/` | Shared protocols and utilities |
| `dashboard/` | User interface |
| `tests/` | Automated verification |
| `docs/` | Architecture and development reports |
| `main.py` | Development CLI |

---

# 13. Development Roadmap

| Phase | Objective | Status |
|---|---|---|
| Phase 13 | Core architecture and policy engine | ✅ Completed on main |
| Phase 14 | Authentication and task control | 🔵 Branch work exists |
| Phase 16 | Decentralized intelligence | 🟡 In progress |
| Phase 16 completion | Real training and benchmarking | 🟡 Pending verification |
| Phase 17 | Autonomous planning and voice intelligence | Proposed |
| Phase 18 | Native desktop and Android application | Planned |
| Phase 19 | Advanced distributed intelligence | Proposed |
| Phase 20 | Personal production release | Proposed |

### Recommended implementation order

```mermaid
flowchart TD
    A["Complete Real Model Training"]
    A --> B["Benchmark and Select Models"]
    B --> C["Deploy Verified JARVIS Model"]
    C --> D["Test Physical Device Communication"]
    D --> E["Autonomous Task Planning"]
    E --> F["Multilingual Voice Assistant"]
    F --> G["Desktop and Android Applications"]
    G --> H["Continuous Learning"]
    H --> I["Complete System Testing"]
    I --> J["JARVIS Personal Release"]
```

---

# 14. Final Vision

Imagine waking up in the morning and saying:

> **“Hey Jarvis, what are my tasks today?”**

JARVIS checks your authorized calendar, reminders, project history and connected devices.

You then say:

> **“Continue yesterday's project, fix the pending errors, run the tests and prepare a report.”**

JARVIS identifies the project, selects a suitable device and model, requests any necessary permissions, completes the work and reports verified results.

Later, while you are at college, you can access the same assistant through your mobile, communicate with your home computer and continue your work.

**One personal assistant. Multiple independent devices. Local intelligence. Shared authorized memory. Continuous improvement. No mandatory central server.**

The decentralized foundation already exists in your [Phase 16 development branch](https://github.com/Siva9664/Jarvis/blob/phase-16-decentralized-foundation/docs/phases/phase-16-progress.md). The next major milestone is integrating those individual capabilities into one reliable, end-to-end intelligent assistant.
