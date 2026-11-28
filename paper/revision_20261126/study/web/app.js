"use strict";

/*
 * Bilingual (zh / en) standalone frontend for the 2-condition x 3-scenario
 * operator recovery decision study (14 rounds: 2 practice + 12 scored in
 * 4 counterbalanced blocks, with block-level NASA-TLX + Trust ratings).
 *
 * Anti-leakage guarantee:
 *   - All /api/status responses pass through a strict allow-list sanitizer
 *     before entering app state or DOM. Fields such as correct_action,
 *     oracle, scenario, vignette_id, true_height_mm, or drift_mm are dropped.
 *   - No recommendation, star, ranking, or best-action highlight is ever shown.
 *   - Stage bars explicitly report probability of feasibility (PoF, higher = safer).
 */

(function () {
  const API = Object.freeze({
    status: "/api/status",
    start: "/api/start",
    choose: "/api/choose",
    rate: "/api/rate",
    post: "/api/post",
    timeout: "/api/timeout",
  });

  const VALID_STATES = new Set(["ready", "active", "block_rating", "complete"]);
  const ACTION_CHOICES = ["REALIGN", "REPICK", "CONTINUE"];
  const STAGE_KEYS = ["grasp", "lift", "transport", "insert"];
  const TLX_KEYS = ["mental", "physical", "temporal", "performance", "effort", "frustration"];
  const JIAN_COUNT = 12;

  const PARTICIPANT_STORAGE_KEY = "operator_recovery_study_participant";
  const LANG_STORAGE_KEY = "operator_recovery_study_lang";
  const STAGE_W = 1360;
  const STAGE_H = 840;
  const ROUND_SECONDS = 90;
  const FETCH_TIMEOUT_MS = 15000;
  const HEIGHT_MIN = 50;
  const HEIGHT_MAX = 120;

  /* ---------------------------------------------------------------------
   * Complete bilingual copy dictionary (default: zh)
   * ------------------------------------------------------------------ */

  const I18N = Object.freeze({
    zh: {
      htmlLang: "zh-CN",
      docTitle: "操作员恢复决策研究",
      skipLink: "跳转到主要内容",
      brandTitle: "操作员恢复决策研究",
      brandSubIdle: "约 15 分钟 · 虚拟桌面操作恢复任务",
      brandSubActive: "虚拟桌面离心管转移恢复决策界面",
      langAria: "界面语言切换",
      chipParticipant: "被试编号",
      chipRound: "当前轮次",
      chipBlock: "计分组",
      chipCompleted: "已完成",
      states: {
        ready: "待开始",
        active: "计时中",
        block_rating: "本组评分",
        complete: "全部完成",
      },
      practiceBadge: "练习轮（不计分）",
      practiceDesc: "用于熟悉界面与操作流程",
      practiceShort: "练习轮（不计分）",
      footerIdle: "仅在本机保存被试编号与语言偏好，不收集个人身份信息。",
      footerLoading: "正在连接实验服务器…",
      footerRound: "仅展示客观状态与模型证据，所有恢复动作均不排序、不推荐。",
      footerPost: "问卷结果将匿名保存至实验服务器。",
      footerComplete: "感谢您参与本次研究。",
      btnRefresh: "刷新状态",
      btnChangeParticipant: "切换被试",
      btnNewParticipant: "开始新被试",
      confirmChangeParticipant: "确定返回被试登录页吗？已提交的实验记录将保留在服务器上。",
      alertPrefix: "提示：",
      btnDismiss: "关闭",
      btnCheckStatus: "检查状态",
      btnTryAgain: "重试",
      btnRetryTimeout: "重试记录超时",

      // Gate / Welcome
      gateEyebrow: "人机交互恢复决策实验 · 约 15 分钟",
      gateTitle: "欢迎参加操作员恢复决策实验",
      gateLead: "本实验通过真实物理仿真桌面画面，研究在机械臂离心管转移失败后，不同界面信息如何帮助操作员判断恢复动作。",
      overviewItems: [
        {
          title: "14 轮任务（约 15 分钟）",
          desc: "包含 2 轮不计分练习与 12 轮计分任务（分为 4 组，每组 3 轮）。",
        },
        {
          title: "每轮限时与简短评分",
          desc: "每轮 90 秒内选择恢复动作并评估信心；仅在每组 3 轮结束后填写一次简短评分。",
        },
        {
          title: "匿名记录与知情说明",
          desc: "仅通过匿名被试编号记录操作与问卷，实验结束后将提供完整研究说明。",
        },
      ],
      guideHeading: "三种可选恢复动作说明",
      guideActions: [
        {
          title: "重新标定 (REALIGN)",
          desc: "当系统显示的点击映射高度与桌面真实管身位置可能发生空间配准漂移时，重新执行标定。",
        },
        {
          title: "重选抓点/参数 (REPICK)",
          desc: "当空间配准正常、但当前所选抓取高度或动作参数本身不合适时，重新选择抓点或参数。",
        },
        {
          title: "保持当前继续 (CONTINUE)",
          desc: "当当前抓取位置与配准状态均合理、失败属于偶发扰动时，保持当前设置直接继续重试。",
        },
      ],
      consentLabel: "我已阅读上述流程（约 15 分钟），知晓实验部分轮次可能包含模拟的偏差或误报反馈（实验结束后将完整说明），并自愿参加本次匿名实验。",
      codeLabel: "请输入被试编号",
      codePlaceholder: "P001",
      codeHint: "格式：P000–P999 或 R000–R999（断线刷新可输入同一编号继续）",
      btnEnterStudy: "同意并进入实验",
      errCodeInvalid: "请输入有效的被试编号，格式为 P000–P999 或 R000–R999。",
      errConsentRequired: "请先勾选知情同意复选框后再进入实验。",
      loadingEyebrow: "会话连接",
      loadingTitle: "正在加载实验进度…",
      loadingDesc: (code) => `正在获取被试 ${code} 的当前状态。`,

      // Left column: Visual Scene Panel
      sceneCardTitle: "桌面视觉场景与失败摘要",
      sceneCardSub: "MuJoCo 物理仿真斜视桌面视图",
      sceneTag: "场景视图",
      sceneCaption: "虚拟仿真桌面视图 · 展示当前点击映射位置",
      sceneImgAlt: "机械臂桌面离心管转移仿真视图，展示当前映射点击位置",
      sceneImgLoading: "正在加载桌面仿真视图…",
      sceneImgError: "桌面仿真图像未能加载，请刷新状态。",
      heightBadgeLabel: "显示高度",
      factStage: "失败阶段",
      factHeight: "界面显示抓取高度",
      feedbackHeading: "本轮系统反馈",
      feedbackEmpty: "本轮未报告额外系统反馈。",
      paramsHeading: "场景参考参数",
      paramLabels: {
        source: "起始坐标",
        target: "目标坐标",
        table: "桌面高度",
        barrier: "隔板高度",
        mass: "质量倍率",
        friction: "摩擦系数",
      },
      notReported: "未报告",
      stages: {
        grasp: "抓取 (Grasp)",
        lift: "抬起 (Lift)",
        transport: "搬运 (Transport)",
        insert: "插入 (Insert)",
      },
      stagesShort: {
        grasp: "抓取 Grasp",
        lift: "抬起 Lift",
        transport: "搬运 Transport",
        insert: "插入 Insert",
      },

      // Right column top: Evidence Card (C1 vs C2)
      c1Title: "系统摘要（基础界面）",
      c1Sub: "仅呈现失败状态与基础场景信息",
      c1Tag: "基础模式",
      c1BoxTitle: "本组不展示信念视图",
      c1BoxDesc: "请直接结合左侧桌面仿真视图、失败阶段、显示抓取高度与系统反馈，判断并选择恢复动作。",
      c1NoticeTitle: "界面对照说明",
      c1NoticeDesc: "本模式下不提供分阶段可行概率、高度可行带标尺或反事实变化估计，以保持与实验条件的严格对照。",

      c2Title: "信念视图（模型证据）",
      c2Sub: "分阶段可行概率、高度带与反事实变化估计",
      c2Tag: "信念视图",
      c2UnavailableTitle: "暂无信念视图数据",
      c2UnavailableDesc: "服务器未返回本轮的模型证据面板。",
      pofHeading: "分阶段可行概率 (PoF，越高越安全)",
      pofHint: "数值越高越安全 · ± 不确定性",
      bandHeading: "管身可行高度带 (70–82 mm)",
      bandHint: (lo, hi) => `安全管身区间 ${lo}–${hi} mm`,
      bandAxis: (lo, hi) => `可行带 ${lo}–${hi} mm`,
      bandOutsideScale: "超出 50–120 mm 标尺范围",
      bandInsideNote: (lo, hi) => `位于 ${lo}–${hi} mm 管身可行带内`,
      bandAboveNote: (lo, hi) => `高于 ${lo}–${hi} mm 管身可行带`,
      bandBelowNote: (lo, hi) => `低于 ${lo}–${hi} mm 管身可行带`,
      deltaHeading: "反事实预期 PoF 变化 (Δ)",
      deltaHint: "客观模型估计 · 不做动作推荐",
      deltaRealign: "重新标定 REALIGN Δ",
      deltaRepick: "重选参数 REPICK Δ",
      deltaSub: "预期可行概率变化",
      deltaCaution: "提示：反事实预测 Δ 可能受单通道噪声影响，请结合左侧实景放大镜、阶段可行概率与配准残差综合判断。",
      notesHeading: "客观证据说明",

      // Right column bottom: Decision Panel & Ready Card (pre-start blinding)
      decisionTitle: "恢复决策",
      hintReady: "点击“开始本轮”后将呈现本轮桌面场景与界面信息，并立即启动 90 秒决策计时。",
      hintActive: "请选择一项恢复动作，调整信心滑块，然后点击“提交决策”。",
      hintSubmitting: "正在提交本轮决策…",
      hintTimeUp: "时间已到，正在记录本轮超时…",
      hintBlockRating: "本组 3 轮已完成，请完成弹窗中的本组评分。",
      btnStartRound: "▶ 开始本轮（显示题目并开始计时）",
      btnStarting: "正在开始…",
      readyCondC1: "基础界面模式",
      readyCondC2: "信念视图模式",
      readyEyebrowPractice: "练习轮（不计分）",
      readyEyebrowScored: (bNum, nBlocks, bRound, bSize) => `第 ${bNum} / ${nBlocks} 计分组 · 本组第 ${bRound} / ${bSize} 轮`,
      readyTitle: (r, total, condLabel) => `准备开始第 ${r} / ${total} 轮 · ${condLabel}`,
      readyLead: (sec) => `点击下方按钮后将立即显示本轮桌面场景与界面信息，并同步启动 ${sec} 秒决策计时。请仔细观察后再点击恢复动作。`,
      readyTimeChip: (sec) => `本轮限时 ${sec} 秒`,
      readyBlockRatingTitle: "本组任务已完成",
      readyBlockRatingDesc: "请在弹出的评分窗口中完成本组负荷与信任度评分。",
      timerLimit: "本轮时限",
      timerLeft: "剩余时间",
      timerUp: "时间已到",
      timerStopped: "已暂停",
      timerRated: "等待评分",
      actions: {
        REALIGN: { main: "重新标定 (REALIGN)", sub: "重置相机-桌面配准" },
        REPICK: { main: "重选抓点/参数 (REPICK)", sub: "更改抓取高度或参数" },
        CONTINUE: { main: "保持当前继续 (CONTINUE)", sub: "沿用当前设置重试" },
      },
      confidenceLabel: "决策信心",
      confidenceSub: "对本次选择的把握",
      confidenceLow: "0% 完全不确定",
      confidenceHigh: "100% 非常确定",
      selectionNone: "请先在上方选择一项恢复动作",
      selectionReady: (actionLabel, conf) => `已选：${actionLabel} · 信心 ${conf}%`,
      btnSubmitChoice: "提交决策",
      btnSubmittingChoice: "提交中…",
      toastRoundRecorded: (r) => `第 ${r} 轮决策已记录，请准备开始下一轮。`,
      toastRoundTimeout: (r) => `第 ${r} 轮已记录为超时，请准备开始下一轮。`,
      toastBlockSaved: (b) => `第 ${b} 组评分已保存，请准备进入下一组任务。`,

      // Block-level NASA-TLX + Trust Modal
      modalEyebrow: (bNum, nBlocks, roundsText) => `第 ${bNum} / ${nBlocks} 计分组评分 · 涵盖第 ${roundsText} 轮`,
      modalTitle: "本组任务已完成，请进行简短评分",
      modalSub: "请回顾刚才完成的这一组 3 轮任务，完成 6 项 NASA-TLX 负荷评分与 1 项系统信任评分（拖动或点击每条滑块即可作答）。",
      tlxLegend: "NASA-TLX 任务负荷量表（0–100）",
      tlxHint: "请根据刚才这 3 轮任务的整体感受逐项评分；每条滑块均需操作后方可提交。",
      tlxFields: {
        mental: { label: "脑力需求 (Mental Demand)", low: "0 极低", high: "100 极高" },
        physical: { label: "体力需求 (Physical Demand)", low: "0 极低", high: "100 极高" },
        temporal: { label: "时间压力 (Temporal Demand)", low: "0 极低", high: "100 极高" },
        performance: { label: "任务表现 (Performance)", low: "0 非常满意（最佳）", high: "100 非常差（最差）" },
        effort: { label: "努力程度 (Effort)", low: "0 极轻松", high: "100 极费力" },
        frustration: { label: "挫败感 (Frustration)", low: "0 极低", high: "100 极高" },
      },
      trustLegend: "本组系统信任度（0–100）",
      trustHint: "请评价您在刚才这组任务中对该决策辅助系统的整体信任程度。",
      trustLabel: "本组任务中对系统的信任度 (Trust)",
      trustLow: "0 完全不信任",
      trustHigh: "100 完全信任",
      sliderUnset: "未作答",
      modalProgressDone: "全部 7 项评分已完成，可以提交。",
      modalProgressPart: (n) => `已完成 ${n} / 7 项，请点击或拖动其余滑块。`,
      btnSubmitRatings: "提交本组评分",
      btnSavingRatings: "保存中…",
      errRateIncomplete: "请先完成全部 6 项 NASA-TLX 与 1 项信任评分后再提交。",

      // Post-session Jian 12-item (1–7 Likert)
      postEyebrow: "最终问卷",
      postTitle: "实验后信任量表与简短反馈",
      postSub: "全部 14 轮任务已完成！请完成 12 项 Jian 信任量表（1–7 分）并留下简短体验说明。",
      jianLegend: "Jian 系统信任量表（12 题 · 1–7 级李克特量表）",
      jianScaleLow: "1 = 完全不同意",
      jianScaleMid: "4 = 中立",
      jianScaleHigh: "7 = 完全同意（部分题目为反向表述，请按字面意思作答）",
      jianItems: [
        "该系统是值得依靠的（Dependable）。",
        "该系统的表现是稳定可靠的（Reliable）。",
        "该系统值得信赖（Trustworthy）。",
        "我可以信任该系统。",
        "该系统具有欺骗性。",
        "该系统的行为方式令人感觉不够透明。",
        "我对系统的意图、行为或输出持怀疑态度。",
        "我对使用该系统心存戒备。",
        "该系统的行为可能会导致不良后果。",
        "该系统并不可靠。",
        "该系统的表现不够稳定。",
        "我对使用该系统有信心。",
      ],
      commentLabel: "简短开放反馈（必填，一句话）",
      commentPlaceholder: "例如：您主要依据哪些信息做出恢复判断？对两种界面有什么感受？",
      debriefCheckLabel: "我已知晓本实验包含部分模拟的偏差或误报反馈，并确认提交我的匿名实验数据。",
      postProgressDone: "全部必填项已完成，可以提交。",
      postProgressMissing: (count, parts) => `已评 ${count}/12 题${parts.length ? " · 待填：" + parts.join("、") : ""}`,
      postMissingComment: "简短反馈",
      postMissingDebrief: "确认勾选",
      btnSubmitPost: "提交问卷并查看实验说明",
      btnSubmittingPost: "提交中…",
      errPostIncomplete: "请完成全部 12 道量表题、填写简短反馈并勾选确认后再提交。",

      // Final Debrief screen
      debriefEyebrow: "实验完成",
      debriefTitle: "实验完成与说明",
      debriefThanks: (code) => `非常感谢您的参与！被试编号 ${code} 的全部 14 轮任务记录、分组评分与问卷均已安全保存。`,
      debriefBoxTitle: "关于本研究的重要说明（Debrief）",
      debriefBoxBody: "本实验旨在评估透明的模型证据面板（信念视图：包含分阶段可行概率、高度可行带与反事实变化量）相比传统基础失败摘要，能否帮助操作员在机械臂操作失败后更准确地辨别故障原因。为检验操作员在面对误导性告警时的判断能力，部分轮次中刻意设置了模拟的“误报配准漂移”文字告警（实际抓点位于安全带内）或模拟的配准偏移画面。所有数据均仅以匿名编号存储用于学术分析。",
      debriefCloseHint: "如您对实验有任何疑问，欢迎随时联系实验人员。您现在可以关闭此窗口，或点击下方按钮进入下一位被试。",

      // Errors & announcements
      errUnexpectedStatus: "服务器返回了异常的状态格式，请刷新状态重试。",
      errGeneric: "请求未能完成，请重试。",
      errTimeoutNet: "实验服务器响应超时，请检查连接后重试。",
      errNetwork: "无法连接到实验服务器，请检查网络连接。",
      errBadJson: "无法解析服务器返回的响应数据。",
      errRoundNotStarted: "本轮未能启动，请刷新状态后重试。",
      errChoiceNotRecorded: "本次决策未被记录，请重新提交。",
      errReconcileChoose: "无法确认决策是否保存，请先点击“检查状态”。",
      errTimeoutStillActive: "倒计时已归零但服务器仍显示本轮进行中，请重试记录超时。",
      errRateUnconfirmed: "未能确认本组评分是否保存，请点击“检查状态”。",
      errPostUnconfirmed: "未能确认问卷是否已保存，请勿重复提交，先点击“检查状态”。",
      announceSecLeft: (s) => `剩余 ${s} 秒。`,
      announceTimeUp: "时间已到，正在记录本轮。",
      announceRoundReady: (r, n) => `第 ${r} 轮（共 ${n} 轮）已准备就绪。`,
      announceRoundStart: (r) => `第 ${r} 轮开始计时。`,
    },

    en: {
      htmlLang: "en",
      docTitle: "Operator Recovery Study",
      skipLink: "Skip to main content",
      brandTitle: "Operator Recovery Study",
      brandSubIdle: "~15 min · Simulated tabletop recovery task",
      brandSubActive: "Tabletop tube-transfer recovery decision interface",
      langAria: "Interface language toggle",
      chipParticipant: "Participant",
      chipRound: "Round",
      chipBlock: "Block",
      chipCompleted: "Done",
      states: {
        ready: "Ready",
        active: "Active",
        block_rating: "Block rating",
        complete: "Complete",
      },
      practiceBadge: "PRACTICE (not scored)",
      practiceDesc: "For familiarization only",
      practiceShort: "PRACTICE (not scored)",
      footerIdle: "Only your participant code and language preference are saved locally.",
      footerLoading: "Connecting to study server…",
      footerRound: "Objective evidence only. Actions are never ranked or recommended.",
      footerPost: "Questionnaire responses are saved anonymously to the study server.",
      footerComplete: "Thank you for participating in this study.",
      btnRefresh: "Refresh status",
      btnChangeParticipant: "Change participant",
      btnNewParticipant: "New participant",
      confirmChangeParticipant: "Return to participant entry? Submitted responses remain safely stored on the server.",
      alertPrefix: "Notice: ",
      btnDismiss: "Dismiss",
      btnCheckStatus: "Check status",
      btnTryAgain: "Try again",
      btnRetryTimeout: "Retry timeout",

      // Gate / Welcome
      gateEyebrow: "Human–Robot Recovery Decision Study · ~15 Minutes",
      gateTitle: "Welcome to the Operator Recovery Study",
      gateLead: "Using physics-simulated tabletop scenes, this study investigates how different diagnostic interfaces help operators choose recovery actions after a failed centrifuge-tube transfer.",
      overviewItems: [
        {
          title: "14 Rounds (~15 Minutes)",
          desc: "2 unscored practice rounds followed by 12 scored rounds (4 blocks × 3 rounds).",
        },
        {
          title: "90 s Timer & Brief Block Ratings",
          desc: "Choose one action + confidence within 90 s per round; brief NASA-TLX & Trust rating only after each 3-round block.",
        },
        {
          title: "Anonymous & Debriefed",
          desc: "Tracked solely by anonymous participant code. Full scientific debrief is provided upon completion.",
        },
      ],
      guideHeading: "Three Recovery Actions",
      guideActions: [
        {
          title: "REALIGN",
          desc: "Recalibrate camera-to-table spatial registration when mapped coordinates appear shifted from the visible tube.",
        },
        {
          title: "REPICK",
          desc: "Select a new grasp location or parameters when registration is accurate but the chosen grasp is suboptimal.",
        },
        {
          title: "CONTINUE",
          desc: "Retry with the current setup when grasp position and registration are valid and the failure looks transient.",
        },
      ],
      consentLabel: "I understand the ~15-minute study procedure, acknowledge that some rounds may include simulated misleading or false-alarm feedback (fully explained in the debrief), and consent to participate anonymously.",
      codeLabel: "Participant Code",
      codePlaceholder: "P001",
      codeHint: "Format: P000–P999 or R000–R999 (re-enter the same code to resume)",
      btnEnterStudy: "Consent & Start Study",
      errCodeInvalid: "Enter a valid participant code in format P000–P999 or R000–R999.",
      errConsentRequired: "Please check the informed consent box before starting.",
      loadingEyebrow: "Session",
      loadingTitle: "Loading session…",
      loadingDesc: (code) => `Checking saved progress for ${code}.`,

      // Left column: Visual Scene Panel
      sceneCardTitle: "Visual Scene & Failure Summary",
      sceneCardSub: "MuJoCo physics-simulated oblique tabletop view",
      sceneTag: "Scene View",
      sceneCaption: "Simulated tabletop view · Showing current mapped click location",
      sceneImgAlt: "Simulated tabletop robot tube-transfer scene showing current mapped click location",
      sceneImgLoading: "Loading simulated tabletop view…",
      sceneImgError: "Tabletop scene image failed to load. Try refreshing status.",
      heightBadgeLabel: "Displayed height",
      factStage: "Failed stage",
      factHeight: "Displayed grasp height",
      feedbackHeading: "System feedback",
      feedbackEmpty: "No additional system feedback was reported for this round.",
      paramsHeading: "Scene parameters",
      paramLabels: {
        source: "Source XY",
        target: "Target XY",
        table: "Table Z",
        barrier: "Barrier",
        mass: "Mass scale",
        friction: "Friction",
      },
      notReported: "Not reported",
      stages: {
        grasp: "Grasp",
        lift: "Lift",
        transport: "Transport",
        insert: "Insert",
      },
      stagesShort: {
        grasp: "Grasp",
        lift: "Lift",
        transport: "Transport",
        insert: "Insert",
      },

      // Right column top: Evidence Card (C1 vs C2)
      c1Title: "Failure Summary (Baseline)",
      c1Sub: "Baseline view without Belief View panel",
      c1Tag: "Baseline",
      c1BoxTitle: "Belief View not shown in this block",
      c1BoxDesc: "Use the simulated tabletop image, failed stage, displayed grasp height, and system feedback on the left to choose your recovery action.",
      c1NoticeTitle: "Controlled comparison",
      c1NoticeDesc: "Stage feasibility probabilities, feasible barrel band gauge, and counterfactual deltas are omitted in this condition.",

      c2Title: "Belief View (Model Evidence)",
      c2Sub: "Stage feasibility, height band & counterfactual deltas",
      c2Tag: "Belief View",
      c2UnavailableTitle: "Belief View unavailable",
      c2UnavailableDesc: "The study server did not return model evidence for this round.",
      pofHeading: "Stage probability of feasibility (higher = safer)",
      pofHint: "Higher = safer · ± std",
      bandHeading: "Feasible barrel band (70–82 mm)",
      bandHint: (lo, hi) => `Safe barrel range ${lo}–${hi} mm`,
      bandAxis: (lo, hi) => `band ${lo}–${hi} mm`,
      bandOutsideScale: "outside 50–120 mm scale",
      bandInsideNote: (lo, hi) => `Inside ${lo}–${hi} mm feasible band`,
      bandAboveNote: (lo, hi) => `Above ${lo}–${hi} mm feasible band`,
      bandBelowNote: (lo, hi) => `Below ${lo}–${hi} mm feasible band`,
      deltaHeading: "Counterfactual expected PoF Δ",
      deltaHint: "Objective estimate · no recommendation",
      deltaRealign: "REALIGN Δ",
      deltaRepick: "REPICK Δ",
      deltaSub: "Expected PoF change",
      deltaCaution: "Note: Counterfactual Δ estimates can be noisy; cross-check against the scene magnifier, stage PoFs, and registration residual.",
      notesHeading: "Objective evidence note",

      // Right column bottom: Decision Panel & Ready Card (pre-start blinding)
      decisionTitle: "Recovery Decision",
      hintReady: "Press Start Round to reveal this round's scene and start the 90-second timer immediately.",
      hintActive: "Select one recovery action, adjust your confidence slider, and click Submit Decision.",
      hintSubmitting: "Submitting your decision…",
      hintTimeUp: "Time is up. Recording timeout…",
      hintBlockRating: "Block complete. Please submit the block rating dialog.",
      btnStartRound: "▶ Start Round (Reveal Task & Start Timer)",
      btnStarting: "Starting…",
      readyCondC1: "Baseline Interface",
      readyCondC2: "Belief View",
      readyEyebrowPractice: "Practice Round (Not Scored)",
      readyEyebrowScored: (bNum, nBlocks, bRound, bSize) => `Block ${bNum} of ${nBlocks} · Round ${bRound} of ${bSize}`,
      readyTitle: (r, total, condLabel) => `Ready for Round ${r} of ${total} · ${condLabel}`,
      readyLead: (sec) => `Press the button below to reveal this round's tabletop scene and interface information and start the ${sec}-second decision timer immediately.`,
      readyTimeChip: (sec) => `Time limit: ${sec} s`,
      readyBlockRatingTitle: "Block Complete",
      readyBlockRatingDesc: "Please complete the workload and trust ratings in the dialog.",
      timerLimit: "Time limit",
      timerLeft: "Time left",
      timerUp: "Time up",
      timerStopped: "Stopped",
      timerRated: "Rating",
      actions: {
        REALIGN: { main: "REALIGN", sub: "Recalibrate registration" },
        REPICK: { main: "REPICK", sub: "Change grasp / params" },
        CONTINUE: { main: "CONTINUE", sub: "Retry current setup" },
      },
      confidenceLabel: "Confidence",
      confidenceSub: "in this choice",
      confidenceLow: "0% Not confident",
      confidenceHigh: "100% Completely confident",
      selectionNone: "Select one recovery action above",
      selectionReady: (actionLabel, conf) => `Selected: ${actionLabel} · Confidence ${conf}%`,
      btnSubmitChoice: "Submit Decision",
      btnSubmittingChoice: "Submitting…",
      toastRoundRecorded: (r) => `Round ${r} decision recorded. Ready for the next round.`,
      toastRoundTimeout: (r) => `Round ${r} timed out and recorded. Ready for the next round.`,
      toastBlockSaved: (b) => `Block ${b} ratings saved. Ready for the next block.`,

      // Block-level NASA-TLX + Trust Modal
      modalEyebrow: (bNum, nBlocks, roundsText) => `Block ${bNum} of ${nBlocks} Rating · Rounds ${roundsText}`,
      modalTitle: "Block complete — please rate this block",
      modalSub: "Reflect on the 3 rounds you just completed. Rate all 6 NASA-TLX items and overall Trust (move or click each slider to record a value).",
      tlxLegend: "NASA-TLX Workload (0–100)",
      tlxHint: "Rate the 3-round block you just completed. Every slider must be set before submitting.",
      tlxFields: {
        mental: { label: "Mental Demand", low: "0 Very Low", high: "100 Very High" },
        physical: { label: "Physical Demand", low: "0 Very Low", high: "100 Very High" },
        temporal: { label: "Temporal Demand", low: "0 Very Low", high: "100 Very High" },
        performance: { label: "Performance", low: "0 Perfect (Best)", high: "100 Failure (Worst)" },
        effort: { label: "Effort", low: "0 Very Low", high: "100 Very High" },
        frustration: { label: "Frustration", low: "0 Very Low", high: "100 Very High" },
      },
      trustLegend: "System Trust (0–100)",
      trustHint: "Rate your overall trust in the interface during this 3-round block.",
      trustLabel: "Trust in the system during this block",
      trustLow: "0 No trust",
      trustHigh: "100 Complete trust",
      sliderUnset: "Not set",
      modalProgressDone: "All 7 ratings recorded.",
      modalProgressPart: (n) => `${n} of 7 ratings recorded. Interact with each slider to set a value.`,
      btnSubmitRatings: "Submit Block Ratings",
      btnSavingRatings: "Saving…",
      errRateIncomplete: "Please rate all 6 NASA-TLX items and the Trust item before submitting.",

      // Post-session Jian 12-item (1–7 Likert)
      postEyebrow: "Final Questionnaire",
      postTitle: "Post-Session Trust Scale & Comment",
      postSub: "All 14 rounds are complete! Rate all 12 Jian trust items (1–7 Likert) and leave a brief comment.",
      jianLegend: "Jian 12-Item Trust Scale (1–7 Likert)",
      jianScaleLow: "1 = Not at all",
      jianScaleMid: "4 = Neutral",
      jianScaleHigh: "7 = Completely (some statements are negatively worded; rate as written)",
      jianItems: [
        "The system is dependable.",
        "The system is reliable.",
        "The system is trustworthy.",
        "I can trust the system.",
        "The system is deceptive.",
        "The system behaves in an underhanded manner.",
        "I am suspicious of the system's intent, action, or outputs.",
        "I am wary of the system.",
        "The system's actions will lead to harmful outcomes.",
        "The system is not dependable.",
        "The system is unreliable.",
        "I am confident in the system.",
      ],
      commentLabel: "Short open comment (required, one line)",
      commentPlaceholder: "e.g., What information did you mainly rely on when choosing recovery actions?",
      debriefCheckLabel: "I understand that some rounds contained simulated false-alarm or biased feedback, and confirm submitting my anonymous responses.",
      postProgressDone: "All required fields are complete.",
      postProgressMissing: (count, parts) => `${count}/12 items rated${parts.length ? " · remaining: " + parts.join(", ") : ""}`,
      postMissingComment: "open comment",
      postMissingDebrief: "acknowledgement",
      btnSubmitPost: "Submit & View Debrief",
      btnSubmittingPost: "Submitting…",
      errPostIncomplete: "Complete all 12 Jian items, the short comment, and the confirmation checkbox before submitting.",

      // Final Debrief screen
      debriefEyebrow: "Session Complete",
      debriefTitle: "Study Complete & Debrief",
      debriefThanks: (code) => `Thank you for participating! All 14 rounds, block ratings, and questionnaire responses for ${code} have been saved.`,
      debriefBoxTitle: "Scientific Debrief",
      debriefBoxBody: "This study evaluates whether presenting transparent model evidence (Belief View: stage feasibility probabilities, barrel height band, and counterfactual deltas) helps operators diagnose failures more accurately than a baseline failure summary. To test resilience against misleading cues, some rounds intentionally included simulated false-alarm drift alerts (where the grasp was already inside the safe 70–82 mm band) or simulated registration offsets. All responses are stored strictly under your anonymous code for academic research.",
      debriefCloseHint: "Please let the experimenter know if you have any questions. You may close this tab or start a new participant session below.",

      // Errors & announcements
      errUnexpectedStatus: "The study server returned an unexpected status response. Please refresh.",
      errGeneric: "The request could not be completed. Please try again.",
      errTimeoutNet: "The study server did not respond in time. Check the connection and try again.",
      errNetwork: "Could not reach the study server. Check the connection and try again.",
      errBadJson: "The study server returned an unreadable response.",
      errRoundNotStarted: "The round did not start. Refresh status and try again.",
      errChoiceNotRecorded: "The decision was not recorded. Please submit again.",
      errReconcileChoose: "Could not confirm whether your decision was saved. Use Check status before retrying.",
      errTimeoutStillActive: "The server still reports this round as active at 00:00. Retry recording timeout.",
      errRateUnconfirmed: "Could not confirm whether block ratings were saved. Use Check status.",
      errPostUnconfirmed: "Could not confirm whether the questionnaire was saved. Do not resubmit; check status first.",
      announceSecLeft: (s) => `${s} seconds remaining.`,
      announceTimeUp: "Time is up. Recording round.",
      announceRoundReady: (r, n) => `Round ${r} of ${n} ready.`,
      announceRoundStart: (r) => `Round ${r} started.`,
    },
  });

  const els = {
    stage: document.getElementById("stage"),
    topbar: document.getElementById("topbar"),
    practice: document.getElementById("practice"),
    practiceBadge: document.getElementById("practice-badge"),
    practiceDesc: document.getElementById("practice-desc"),
    alert: document.getElementById("alert"),
    main: document.getElementById("main"),
    footer: document.getElementById("footer"),
    overlay: document.getElementById("overlay"),
    announcer: document.getElementById("announcer"),
    skipLink: document.getElementById("skip-link"),
  };

  function emptyDecision(round) {
    return {
      round: round === undefined ? null : round,
      choice: null,
      confidence: 50,
      initialChoice: null,
      initialChoiceTimeS: null,
      choiceHistory: [],
      roundStartPerfMs: null,
    };
  }

  const app = {
    lang: "zh",
    participant: null,
    status: null,
    screen: "boot",
    busy: null,
    gateDraft: { code: "", consent: false, errorKey: null, errorText: "" },
    decision: emptyDecision(null),
    timer: {
      handle: null,
      deadline: 0,
      fired: false,
      requested: false,
      round: null,
      last: null,
      milestones: new Set(),
    },
    modal: null,
    postState: null,
    justPosted: false,
    lastRoundKey: null,
    locks: { round: false, rating: false, post: false },
  };

  function L() {
    return I18N[app.lang] || I18N.zh;
  }

  /* ---------------------------------------------------------------------
   * Language initialization & live switch (zero state loss)
   * ------------------------------------------------------------------ */

  function detectInitialLang() {
    try {
      const params = new URLSearchParams(window.location.search);
      const q = (params.get("lang") || "").trim().toLowerCase();
      if (q === "zh" || q === "en") {
        saveLang(q);
        return q;
      }
    } catch (_) {
      // Ignore URL parsing errors.
    }
    try {
      const saved = window.localStorage.getItem(LANG_STORAGE_KEY);
      if (saved === "zh" || saved === "en") return saved;
    } catch (_) {
      // Ignore storage errors.
    }
    return "zh";
  }

  function saveLang(lang) {
    try {
      window.localStorage.setItem(LANG_STORAGE_KEY, lang);
    } catch (_) {
      // Optional persistence.
    }
  }

  function applyDocumentLang() {
    const t = L();
    document.documentElement.lang = t.htmlLang;
    document.title = t.docTitle;
    if (els.skipLink) els.skipLink.textContent = t.skipLink;
    if (els.practiceBadge) els.practiceBadge.textContent = t.practiceBadge;
    if (els.practiceDesc) els.practiceDesc.textContent = t.practiceDesc;
  }

  function setLanguage(lang) {
    if ((lang !== "zh" && lang !== "en") || lang === app.lang) return;
    app.lang = lang;
    saveLang(lang);
    applyDocumentLang();
    rerenderCurrentScreenPreservingState();
  }

  function buildLangSwitcher() {
    const zhBtn = h("button", {
      type: "button",
      class: `lang-btn${app.lang === "zh" ? " is-active" : ""}`,
      "aria-pressed": app.lang === "zh" ? "true" : "false",
      "data-lang": "zh",
      text: "中文",
    });
    const enBtn = h("button", {
      type: "button",
      class: `lang-btn${app.lang === "en" ? " is-active" : ""}`,
      "aria-pressed": app.lang === "en" ? "true" : "false",
      "data-lang": "en",
      text: "EN",
    });
    zhBtn.addEventListener("click", () => setLanguage("zh"));
    enBtn.addEventListener("click", () => setLanguage("en"));
    return h("div", {
      class: "lang-switch",
      role: "group",
      "aria-label": L().langAria,
    }, [zhBtn, h("span", { class: "lang-sep", "aria-hidden": "true", text: "|" }), enBtn]);
  }

  function rerenderCurrentScreenPreservingState() {
    renderHeader();
    renderFooter();
    if (app.screen === "gate") {
      renderGate({ preserveDraft: true });
    } else if (app.screen === "loading") {
      renderLoading();
    } else if (app.screen === "round" && app.status) {
      renderRoundScreen(app.status);
      paintTimerForState();
      if (app.modal) {
        rerenderModalPreservingState();
      }
      updateAllControls();
    } else if (app.screen === "post") {
      renderPostScreen({ preserveState: true });
    } else if (app.screen === "complete") {
      renderCompleteScreen();
    }
  }

  /* ---------------------------------------------------------------------
   * DOM & formatting helpers
   * ------------------------------------------------------------------ */

  function h(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [key, value] of Object.entries(attrs)) {
        if (value === null || value === undefined || value === false) continue;
        if (key === "class") {
          node.className = value;
        } else if (key === "text") {
          node.textContent = value;
        } else if (key === "dataset") {
          Object.assign(node.dataset, value);
        } else if (key === "style" && value && typeof value === "object") {
          for (const [prop, propValue] of Object.entries(value)) {
            if (prop.startsWith("--")) node.style.setProperty(prop, String(propValue));
            else node.style[prop] = propValue;
          }
        } else if (key.startsWith("on") && typeof value === "function") {
          node.addEventListener(key.slice(2).toLowerCase(), value);
        } else if (value === true) {
          node.setAttribute(key, "");
        } else {
          node.setAttribute(key, String(value));
        }
      }
    }
    appendChildren(node, children);
    return node;
  }

  function appendChildren(node, children) {
    if (children === null || children === undefined || children === false) return;
    const list = Array.isArray(children) ? children : [children];
    for (const child of list) {
      if (child === null || child === undefined || child === false) continue;
      if (Array.isArray(child)) appendChildren(node, child);
      else node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function toNumber(value) {
    if (typeof value === "number") return Number.isFinite(value) ? value : null;
    if (typeof value === "string" && value.trim() !== "") {
      const parsed = Number(value);
      return Number.isFinite(parsed) ? parsed : null;
    }
    return null;
  }

  function toInt(value) {
    const parsed = toNumber(value);
    return parsed === null ? null : Math.trunc(parsed);
  }

  function clampInt(value, min, max) {
    const parsed = toNumber(value);
    if (parsed === null) return min;
    return Math.max(min, Math.min(max, Math.round(parsed)));
  }

  function fmt(value, digits) {
    const parsed = toNumber(value);
    if (parsed === null) return "—";
    const places = digits === undefined ? 2 : digits;
    let out = parsed.toFixed(places);
    if (out.indexOf(".") !== -1) {
      out = out.replace(/0+$/, "").replace(/\.$/, "");
    }
    return out;
  }

  function fmtFixed(value, digits) {
    const parsed = toNumber(value);
    if (parsed === null) return "—";
    return parsed.toFixed(digits === undefined ? 2 : digits);
  }

  function fmtSigned(value) {
    const parsed = toNumber(value);
    if (parsed === null) return "—";
    if (parsed > 0) return `+${parsed.toFixed(2)}`;
    if (parsed < 0) return parsed.toFixed(2);
    return "0.00";
  }

  function fmtMMSS(seconds) {
    const parsed = toNumber(seconds);
    if (parsed === null || parsed < 0) return "—";
    const total = Math.ceil(parsed);
    const minutes = Math.floor(total / 60);
    const remainder = total % 60;
    return `${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`;
  }

  function textValue(value, limit) {
    if (typeof value !== "string") return null;
    const trimmed = value.trim().slice(0, limit || 2000);
    return trimmed || null;
  }

  function pair(value) {
    if (!Array.isArray(value) || value.length !== 2) return null;
    const first = toNumber(value[0]);
    const second = toNumber(value[1]);
    return first === null || second === null ? null : [first, second];
  }

  function sanitizeStimulusUrl(value) {
    if (typeof value !== "string") return null;
    const trimmed = value.trim();
    if (/^\/api\/stimulus\/[0-9a-f]{12}\.png$/.test(trimmed)) return trimmed;
    return null;
  }

  function initialDecisionKey(pid, round) {
    return `webar_hri_init_${pid}_${round}`;
  }

  function saveInitialDecision(pid, decision) {
    if (!pid || !decision || decision.round === null || decision.round === undefined) return;
    if (!decision.initialChoice || !ACTION_CHOICES.includes(decision.initialChoice)) return;
    try {
      const payload = {
        round: decision.round,
        initialChoice: decision.initialChoice,
        initialChoiceTimeS: decision.initialChoiceTimeS,
        choiceHistory: Array.isArray(decision.choiceHistory) ? decision.choiceHistory : [],
      };
      window.sessionStorage.setItem(initialDecisionKey(pid, decision.round), JSON.stringify(payload));
    } catch (_) {
      // Optional reload persistence.
    }
  }

  function loadInitialDecision(pid, round) {
    if (!pid || round === null || round === undefined) return null;
    try {
      const raw = window.sessionStorage.getItem(initialDecisionKey(pid, round));
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || parsed.round !== round) return null;
      if (!ACTION_CHOICES.includes(parsed.initialChoice)) return null;
      const initT = toNumber(parsed.initialChoiceTimeS);
      if (initT === null || initT < 0) return null;
      const history = Array.isArray(parsed.choiceHistory)
        ? parsed.choiceHistory
            .filter((e) => e && ACTION_CHOICES.includes(e.action) && toNumber(e.elapsed_s) !== null)
            .map((e) => ({ action: e.action, elapsed_s: Number(toNumber(e.elapsed_s).toFixed(4)) }))
        : [];
      return {
        round,
        initialChoice: parsed.initialChoice,
        initialChoiceTimeS: Number(initT.toFixed(4)),
        choiceHistory: history.length
          ? history
          : [{ action: parsed.initialChoice, elapsed_s: Number(initT.toFixed(4)) }],
      };
    } catch (_) {
      return null;
    }
  }

  function clearInitialDecision(pid, round) {
    if (!pid || round === null || round === undefined) return;
    try {
      window.sessionStorage.removeItem(initialDecisionKey(pid, round));
    } catch (_) {
      // Ignore storage errors.
    }
  }

  function clearAllInitialDecisions(pid) {
    try {
      const prefix = pid ? `webar_hri_init_${pid}_` : "webar_hri_init_";
      const toRemove = [];
      for (let i = 0; i < window.sessionStorage.length; i += 1) {
        const key = window.sessionStorage.key(i);
        if (key && key.startsWith(prefix)) toRemove.push(key);
      }
      for (const key of toRemove) window.sessionStorage.removeItem(key);
    } catch (_) {
      // Ignore storage errors.
    }
  }

  function newRequestId(prefix) {
    let token = "";
    try {
      if (globalThis.crypto && typeof globalThis.crypto.randomUUID === "function") {
        token = globalThis.crypto.randomUUID();
      } else if (globalThis.crypto && typeof globalThis.crypto.getRandomValues === "function") {
        const buffer = new Uint32Array(4);
        globalThis.crypto.getRandomValues(buffer);
        token = Array.from(buffer, (part) => part.toString(36)).join("");
      }
    } catch (_) {
      token = "";
    }
    if (!token) token = `${Date.now().toString(36)}${Math.random().toString(36).slice(2)}`;
    return `${prefix}-${token}`.replace(/[^A-Za-z0-9_-]/g, "").slice(0, 64).padEnd(8, "0");
  }

  function delay(ms) {
    return new Promise((resolve) => window.setTimeout(resolve, ms));
  }

  function fitStage() {
    const scale = Math.min(window.innerWidth / STAGE_W, window.innerHeight / STAGE_H, 1);
    els.stage.style.transform = scale < 0.999 ? `scale(${Math.max(0.2, scale)})` : "none";
  }

  function stageLabel(stageKey, shortForm) {
    const t = L();
    if (!stageKey) return t.notReported;
    const k = String(stageKey).toLowerCase();
    const map = shortForm ? t.stagesShort : t.stages;
    return map[k] || stageKey;
  }

  /* ---------------------------------------------------------------------
   * API layer
   * ------------------------------------------------------------------ */

  class ApiError extends Error {
    constructor(message, options) {
      super(message);
      this.name = "ApiError";
      const opts = options || {};
      this.status = opts.status || 0;
      this.definitive = opts.definitive === true;
      this.network = opts.network === true;
    }
  }

  function unexpectedStatus() {
    return new ApiError(L().errUnexpectedStatus, { status: 0, definitive: false });
  }

  function isDefinitive(err) {
    return err instanceof ApiError && err.definitive === true;
  }

  function isTransient(err) {
    if (!(err instanceof ApiError)) return false;
    return err.network || err.status === 0 || err.status === 408 || err.status === 429 || err.status >= 500;
  }

  function errorMessage(err) {
    if (err instanceof ApiError) return err.message;
    return L().errGeneric;
  }

  function normalizeNetworkError(err) {
    if (err instanceof ApiError) return err;
    if (err && err.name === "AbortError") {
      return new ApiError(L().errTimeoutNet, { network: true, definitive: false });
    }
    return new ApiError(L().errNetwork, { network: true, definitive: false });
  }

  function extractServerMessage(value) {
    if (typeof value === "string") {
      const text = value.trim();
      return text ? text.slice(0, 400) : null;
    }
    if (!value || typeof value !== "object" || Array.isArray(value)) return null;
    for (const key of ["error", "detail", "message"]) {
      const item = value[key];
      if (typeof item === "string" && item.trim()) return item.trim().slice(0, 400);
    }
    return null;
  }

  async function fetchWithTimeout(path, body) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
    try {
      return await fetch(path, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(body),
        cache: "no-store",
        credentials: "same-origin",
        signal: controller.signal,
      });
    } finally {
      window.clearTimeout(timer);
    }
  }

  async function readResponseError(response) {
    let message = `HTTP ${response.status}`;
    try {
      const text = await response.text();
      if (text) {
        try {
          const parsed = JSON.parse(text);
          const extracted = extractServerMessage(parsed);
          if (extracted) message = extracted;
        } catch (_) {
          const plain = text.trim();
          if (plain && plain.length <= 300 && plain.indexOf("<") === -1) message = plain;
        }
      }
    } catch (_) {
      // Keep status message.
    }
    const ambiguous = [408, 409, 425, 429].includes(response.status);
    return new ApiError(message, {
      status: response.status,
      definitive: response.status >= 400 && response.status < 500 && !ambiguous,
    });
  }

  async function api(path, makeBody, options) {
    const opts = options || {};
    const attempts = Math.max(1, opts.attempts || 1);
    let lastError = null;

    for (let attempt = 1; attempt <= attempts; attempt += 1) {
      const body = makeBody ? makeBody() : {};
      let response;
      try {
        response = await fetchWithTimeout(path, body);
      } catch (err) {
        const apiErr = normalizeNetworkError(err);
        lastError = apiErr;
        if (opts.safe && attempt < attempts && isTransient(apiErr)) {
          await delay(350 * attempt);
          continue;
        }
        throw apiErr;
      }

      if (!response.ok) {
        const apiErr = await readResponseError(response);
        lastError = apiErr;
        if (opts.safe && attempt < attempts && isTransient(apiErr)) {
          await delay(350 * attempt);
          continue;
        }
        throw apiErr;
      }

      let data;
      try {
        data = await response.json();
      } catch (_) {
        throw new ApiError(L().errBadJson, { status: response.status, definitive: false });
      }

      if (data && typeof data === "object" && !Array.isArray(data) && !data.state) {
        const message = extractServerMessage(data);
        if (message) {
          throw new ApiError(message, { status: response.status, definitive: false });
        }
      }
      return data;
    }

    throw lastError || new ApiError(L().errGeneric);
  }

  function fetchStatusRaw() {
    if (!app.participant) {
      return Promise.reject(new ApiError(L().errCodeInvalid));
    }
    return api(
      API.status,
      () => ({ participant: app.participant, ui_lang: app.lang }),
      { attempts: 2, safe: true }
    );
  }

  /* ---------------------------------------------------------------------
   * Strict status allow-listing (anti-leakage)
   * ------------------------------------------------------------------ */

  function sanitizeStatus(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw unexpectedStatus();
    const state = typeof raw.state === "string" ? raw.state : "";
    if (!VALID_STATES.has(state)) throw unexpectedStatus();

    const status = {
      state,
      round: toInt(raw.round),
      n_rounds: toInt(raw.n_rounds),
      n_completed: toInt(raw.n_completed),
      n_practice: toInt(raw.n_practice),
      n_scored: toInt(raw.n_scored),
      n_blocks: toInt(raw.n_blocks),
      n_blocks_rated: toInt(raw.n_blocks_rated),
      practice: raw.practice === true,
      scored: typeof raw.scored === "boolean" ? raw.scored : null,
      block: toInt(raw.block),
      block_index: toInt(raw.block_index),
      block_round: toInt(raw.block_round),
      block_size: toInt(raw.block_size),
      block_end: raw.block_end === true,
      remaining_sec: toNumber(raw.remaining_sec),
      time_limit_sec: toNumber(raw.time_limit_sec) !== null
        ? toNumber(raw.time_limit_sec)
        : toNumber(raw.time_limit_s),
      started: raw.started === true || state === "active",
      post_done: raw.post_done === true ? true : raw.post_done === false ? false : null,
      condition: null,
      stimulus_url: null,
      scene: null,
      panel: null,
      block_rating: sanitizeBlockRating(raw.block_rating),
      last_round_summary: sanitizeLastRound(raw.last_round_summary),
      last_block_rating_summary: sanitizeLastBlockRating(raw.last_block_rating_summary),
    };

    if (state === "complete") return status;
    if (status.round === null) throw unexpectedStatus();

    status.condition = raw.condition === "C1" || raw.condition === "C2" ? raw.condition : null;
    if (state !== "active" || !status.started) {
      // Pre-start blinding: never populate scene, stimulus_url, or panel before /api/start.
      return status;
    }
    status.scene = sanitizeScene(raw.scene);
    status.stimulus_url = sanitizeStimulusUrl(raw.stimulus_url)
      || (status.scene ? status.scene.stimulus_url : null);
    status.panel = (status.condition === "C2"
      && raw.panel && typeof raw.panel === "object" && !Array.isArray(raw.panel))
      ? sanitizePanel(raw.panel)
      : null;
    return status;
  }

  function sanitizeBlockRating(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    const blockIndex = toInt(raw.block_index);
    const cond = raw.condition === "C1" || raw.condition === "C2" ? raw.condition : null;
    if (blockIndex === null || cond === null) return null;
    const rounds = Array.isArray(raw.rounds)
      ? raw.rounds.map(toInt).filter((v) => v !== null)
      : [];
    return {
      block_index: blockIndex,
      block_number: toInt(raw.block_number) || blockIndex + 1,
      n_blocks: toInt(raw.n_blocks) || 4,
      condition: cond,
      rounds,
    };
  }

  function sanitizeLastRound(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    const round = toInt(raw.round);
    if (round === null || raw.recorded !== true) return null;
    return {
      round,
      practice: raw.practice === true,
      scored: raw.scored === true,
      timed_out: raw.timed_out === true,
      recorded: true,
    };
  }

  function sanitizeLastBlockRating(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    const blockIndex = toInt(raw.block_index);
    if (blockIndex === null || raw.recorded !== true) return null;
    return {
      block_index: blockIndex,
      recorded: true,
    };
  }

  function sanitizeScene(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    return {
      source_xy: pair(raw.source_xy),
      target_xy: pair(raw.target_xy),
      table_z_m: toNumber(raw.table_z_m),
      barrier_m: toNumber(raw.barrier_m),
      mass_scale: toNumber(raw.mass_scale),
      friction: toNumber(raw.friction),
      displayed_height_mm: toNumber(raw.displayed_height_mm),
      failure_stage: textValue(raw.failure_stage, 60),
      feedback: textValue(raw.feedback, 2000),
      feedback_zh: textValue(raw.feedback_zh, 2000),
      stimulus_url: sanitizeStimulusUrl(raw.stimulus_url),
    };
  }

  function sanitizePanel(raw) {
    const stagePof = {};
    const stageUncertainty = {};
    for (const key of STAGE_KEYS) {
      stagePof[key] = raw.stage_pof && typeof raw.stage_pof === "object"
        ? toNumber(raw.stage_pof[key])
        : null;
      stageUncertainty[key] = raw.stage_uncertainty && typeof raw.stage_uncertainty === "object"
        ? toNumber(raw.stage_uncertainty[key])
        : null;
    }
    let band = pair(raw.band_mm);
    if (band && band[0] > band[1]) band = [band[1], band[0]];
    const rawCf = raw.cf && typeof raw.cf === "object" && !Array.isArray(raw.cf) ? raw.cf : null;
    const realignDelta = rawCf && toNumber(rawCf.REALIGN) !== null
      ? toNumber(rawCf.REALIGN)
      : toNumber(raw.realign_delta);
    const repickDelta = rawCf && toNumber(rawCf.REPICK) !== null
      ? toNumber(rawCf.REPICK)
      : toNumber(raw.repick_delta);
    return {
      stage_pof: stagePof,
      stage_uncertainty: stageUncertainty,
      height_mm: toNumber(raw.height_mm),
      band_mm: band,
      realign_delta: realignDelta,
      repick_delta: repickDelta,
      cf: {
        REALIGN: realignDelta,
        REPICK: repickDelta,
      },
      notes: textValue(raw.notes, 2000),
      notes_zh: textValue(raw.notes_zh, 2000),
    };
  }

  function probabilityScale(pof) {
    if (!pof) return "percent";
    const values = STAGE_KEYS.map((k) => toNumber(pof[k])).filter((v) => v !== null);
    if (values.length && values.every((v) => v >= 0 && v <= 1)) return "fraction";
    return "percent";
  }

  function probabilityPercent(value, scale) {
    const parsed = toNumber(value);
    if (parsed === null) return null;
    const pct = scale === "fraction" ? parsed * 100 : parsed;
    return Math.max(0, Math.min(100, pct));
  }

  /* ---------------------------------------------------------------------
   * Alerts, announcements, focus, inert management
   * ------------------------------------------------------------------ */

  function showAlert(message, actions, options) {
    const opts = options || {};
    const actionList = Array.isArray(actions) ? actions : [];
    clear(els.alert);
    const body = h("div", { class: "alert-body" }, [
      h("strong", { class: "alert-title", text: L().alertPrefix }),
      h("span", { text: message }),
    ]);
    const actionWrap = h("div", { class: "alert-actions" });
    for (const action of actionList) {
      const button = h("button", {
        type: "button",
        class: "alert-btn",
        text: action.label,
        "data-alert-action": "",
      });
      button.addEventListener("click", () => {
        if (typeof action.onClick === "function") action.onClick();
      });
      actionWrap.append(button);
    }
    if (!opts.blocking) {
      const dismiss = h("button", {
        type: "button",
        class: "alert-btn alert-btn--quiet",
        text: L().btnDismiss,
        "data-alert-action": "",
      });
      dismiss.addEventListener("click", clearAlert);
      actionWrap.append(dismiss);
    }
    if (actionWrap.childNodes.length) els.alert.append(body, actionWrap);
    else els.alert.append(body);
    els.alert.hidden = false;
  }

  function clearAlert() {
    els.alert.hidden = true;
    clear(els.alert);
  }

  function announce(message) {
    if (!els.announcer) return;
    els.announcer.textContent = "";
    window.setTimeout(() => {
      els.announcer.textContent = message;
    }, 30);
  }

  function focusMainSoon() {
    window.setTimeout(() => {
      if (app.modal) return;
      try {
        els.main.focus({ preventScroll: true });
      } catch (_) {
        els.main.focus();
      }
    }, 0);
  }

  function setBackgroundInert(value) {
    const nodes = [els.topbar, els.practice, els.main, els.footer, els.alert, els.skipLink].filter(Boolean);
    for (const node of nodes) {
      if (value) {
        node.setAttribute("inert", "");
        node.setAttribute("aria-hidden", "true");
      } else {
        node.removeAttribute("inert");
        node.removeAttribute("aria-hidden");
      }
    }
  }

  /* ---------------------------------------------------------------------
   * Timer
   * ------------------------------------------------------------------ */

  function stopTimerHandle() {
    if (app.timer.handle !== null) {
      window.clearInterval(app.timer.handle);
      app.timer.handle = null;
    }
  }

  function resetTimerForRound(round) {
    stopTimerHandle();
    app.timer.round = round;
    app.timer.deadline = 0;
    app.timer.fired = false;
    app.timer.requested = false;
    app.timer.last = null;
    app.timer.milestones = new Set();
  }

  function currentRemaining() {
    if (!app.status || app.status.state !== "active") return 0;
    if (app.timer.fired) return 0;
    if (!app.timer.deadline) return 0;
    return Math.max(0, (app.timer.deadline - performance.now()) / 1000);
  }

  function currentTimeLimitSec() {
    const raw = app.status && toNumber(app.status.time_limit_sec);
    return raw !== null && raw > 0 ? raw : ROUND_SECONDS;
  }

  function roundElapsedSec() {
    const limit = currentTimeLimitSec();
    const startMs = app.decision.roundStartPerfMs;
    if (typeof startMs === "number" && Number.isFinite(startMs)) {
      return Math.max(0, Math.min(limit, (performance.now() - startMs) / 1000));
    }
    return Math.max(0, Math.min(limit, limit - currentRemaining()));
  }

  function startTimer(remainingSec, options) {
    const opts = options || {};
    const status = app.status;
    if (!status || status.state !== "active") return;

    const isNewRound = app.timer.round !== status.round;
    if (isNewRound) {
      app.timer.round = status.round;
      app.timer.fired = false;
      app.timer.requested = false;
      app.timer.milestones = new Set();
    }
    stopTimerHandle();

    const limit = currentTimeLimitSec();
    let remaining = toNumber(remainingSec);
    if (remaining === null) remaining = limit;
    remaining = Math.max(0, Math.min(limit, remaining));

    if (app.timer.fired && remaining > 0) {
      app.timer.fired = false;
      app.timer.requested = false;
      app.timer.milestones = new Set();
    }

    const nowPerf = performance.now();
    app.timer.deadline = nowPerf + remaining * 1000;
    app.timer.last = remaining;

    if (app.decision.round !== status.round) {
      app.decision = emptyDecision(status.round);
    }
    if (opts.justStarted) {
      // Unified decision clock: starts at the exact instant /api/start returns and renders stimulus + panel.
      app.decision.roundStartPerfMs = nowPerf;
    }
    if (app.decision.roundStartPerfMs === null) {
      app.decision.roundStartPerfMs = app.timer.deadline - limit * 1000;
    }
    if (app.decision.initialChoice === null) {
      const savedInit = loadInitialDecision(app.participant, status.round);
      if (savedInit) {
        app.decision.initialChoice = savedInit.initialChoice;
        app.decision.initialChoiceTimeS = savedInit.initialChoiceTimeS;
        app.decision.choiceHistory = savedInit.choiceHistory;
        if (app.decision.choice === null) {
          const lastEntry = savedInit.choiceHistory[savedInit.choiceHistory.length - 1];
          app.decision.choice = lastEntry ? lastEntry.action : savedInit.initialChoice;
        }
        document.querySelectorAll("[data-choice]").forEach((btn) => {
          const isSel = btn.getAttribute("data-choice") === app.decision.choice;
          btn.classList.toggle("is-selected", isSel);
          btn.setAttribute("aria-pressed", isSel ? "true" : "false");
        });
        updateSelectionSummary();
      } else {
        app.decision.initialChoice = null;
        app.decision.initialChoiceTimeS = null;
        app.decision.choiceHistory = [];
      }
    }

    paintTimerForState();
    updateAllControls();

    if (app.timer.fired && remaining <= 0) return;
    app.timer.handle = window.setInterval(tickTimer, 250);
    tickTimer();
  }

  function tickTimer() {
    const status = app.status;
    if (!status || status.state !== "active" || app.timer.fired) return;

    const remaining = Math.max(0, (app.timer.deadline - performance.now()) / 1000);
    app.timer.last = remaining;
    paintTimer(remaining, L().timerLeft, remaining <= 10);

    for (const mark of [60, 30, 10]) {
      if (remaining <= mark && remaining > 0 && !app.timer.milestones.has(mark)) {
        app.timer.milestones.add(mark);
        announce(L().announceSecLeft(mark));
      }
    }

    if (remaining <= 0) {
      stopTimerHandle();
      app.timer.fired = true;
      app.timer.last = 0;
      paintTimer(0, L().timerUp, true);
      updateAllControls();
      setActionHint(L().hintTimeUp);
      announce(L().announceTimeUp);
      if (!app.busy) sendTimeout();
    }
  }

  function paintTimer(seconds, label, urgent) {
    const box = document.getElementById("timer-box");
    const valueEl = document.getElementById("timer-value");
    const labelEl = document.getElementById("timer-label");
    if (!box || !valueEl || !labelEl) return;
    valueEl.textContent = seconds === null || seconds === undefined ? "—" : fmtMMSS(seconds);
    labelEl.textContent = label;
    box.classList.toggle("is-urgent", urgent === true);
  }

  function paintTimerForState() {
    const status = app.status;
    if (!status) return;
    const t = L();
    switch (status.state) {
      case "ready":
        paintTimer(ROUND_SECONDS, t.timerLimit, false);
        break;
      case "active": {
        const sameRound = app.timer.round === status.round;
        const seconds = app.timer.fired
          ? 0
          : (sameRound && app.timer.last !== null ? app.timer.last : status.remaining_sec);
        paintTimer(seconds, app.timer.fired ? t.timerUp : t.timerLeft, app.timer.fired || currentRemaining() <= 10);
        break;
      }
      case "block_rating":
        paintTimer(null, t.timerRated, false);
        break;
      default:
        paintTimer(null, t.timerStopped, false);
    }
  }

  function maybeSendPendingTimeout() {
    const status = app.status;
    if (!status || status.state !== "active" || app.screen !== "round") return;
    if (app.busy || !app.timer.fired || app.timer.requested) return;
    sendTimeout();
  }

  /* ---------------------------------------------------------------------
   * Header, footer, practice banner
   * ------------------------------------------------------------------ */

  function chip(label, value) {
    return h("span", { class: "chip" }, [
      h("span", { class: "k", text: label }),
      h("span", { class: "v", text: value }),
    ]);
  }

  function renderHeader() {
    clear(els.topbar);
    const t = L();
    const brand = h("div", { class: "brand" }, [
      h("div", { class: "brand-mark", "aria-hidden": "true", text: "AR" }),
      h("div", { class: "brand-text" }, [
        h("h1", { text: t.brandTitle }),
        h("p", { text: app.participant ? t.brandSubActive : t.brandSubIdle }),
      ]),
    ]);

    const right = h("div", { class: "topbar-right" });
    if (app.participant) {
      const meta = h("div", { class: "meta" });
      meta.append(chip(t.chipParticipant, app.participant));
      const st = app.status;
      if (st) {
        if (st.state !== "complete" && st.round !== null && st.n_rounds !== null) {
          meta.append(chip(t.chipRound, `${st.round} / ${st.n_rounds}`));
        }
        if (st.state !== "complete" && st.scored && st.block_index !== null && st.block_index >= 0) {
          meta.append(chip(t.chipBlock, `${st.block_index + 1} / ${st.n_blocks || 4}`));
        }
        if (st.n_completed !== null && st.n_rounds !== null) {
          meta.append(chip(t.chipCompleted, `${st.n_completed} / ${st.n_rounds}`));
        }
        meta.append(h("span", {
          class: "status-pill",
          "data-state": st.state,
          text: t.states[st.state] || st.state,
        }));
      }
      right.append(meta);
    }

    right.append(buildLangSwitcher());
    els.topbar.append(brand, right);
  }

  function renderFooter() {
    clear(els.footer);
    const t = L();
    const note = h("span", { class: "footer-note" });
    const actions = h("div", { class: "footer-actions" });

    if (!app.participant) {
      note.textContent = t.footerIdle;
      els.footer.append(note);
      return;
    }
    if (app.screen === "loading") {
      note.textContent = t.footerLoading;
      els.footer.append(note);
      return;
    }

    if (app.screen === "post") note.textContent = t.footerPost;
    else if (app.screen === "complete") note.textContent = t.footerComplete;
    else note.textContent = t.footerRound;

    if (app.screen === "complete") {
      const newBtn = h("button", { type: "button", text: t.btnNewParticipant });
      newBtn.addEventListener("click", startNewParticipant);
      actions.append(newBtn);
    } else {
      if (app.screen === "round") {
        const refresh = h("button", {
          type: "button",
          id: "refresh-status",
          text: t.btnRefresh,
          "data-status-refresh": "",
        });
        refresh.disabled = !!app.busy;
        refresh.addEventListener("click", refreshStatusManual);
        actions.append(refresh);
      }
      const change = h("button", { type: "button", text: t.btnChangeParticipant });
      change.addEventListener("click", changeParticipant);
      actions.append(change);
    }
    els.footer.append(note, actions);
  }

  function setPractice(visible) {
    els.practice.hidden = !visible;
    if (visible) {
      els.practiceBadge.textContent = L().practiceBadge;
      els.practiceDesc.textContent = L().practiceDesc;
    }
  }

  /* ---------------------------------------------------------------------
   * Busy state & control updates
   * ------------------------------------------------------------------ */

  function beginBusy(kind) {
    app.busy = kind || "request";
    els.stage.setAttribute("aria-busy", "true");
    updateAllControls();
  }

  function endBusy() {
    app.busy = null;
    els.stage.setAttribute("aria-busy", "false");
    updateAllControls();
    window.setTimeout(maybeSendPendingTimeout, 0);
  }

  function updateAllControls() {
    const status = app.status;
    const roundLocked = !status
      || status.state !== "active"
      || !!app.busy
      || app.timer.fired
      || app.locks.round
      || currentRemaining() <= 0;

    document.querySelectorAll("[data-choice]").forEach((button) => {
      button.disabled = roundLocked;
    });

    const confidence = document.getElementById("confidence");
    if (confidence) confidence.disabled = roundLocked;

    const submitChoice = document.getElementById("submit-choice");
    if (submitChoice) {
      submitChoice.disabled = roundLocked || !app.decision.choice;
      submitChoice.textContent = app.busy === "choose"
        ? L().btnSubmittingChoice
        : L().btnSubmitChoice;
    }

    const start = document.getElementById("start-round");
    if (start) {
      start.disabled = !status || status.state !== "ready" || !!app.busy;
      start.textContent = app.busy === "start" ? L().btnStarting : L().btnStartRound;
    }

    document.querySelectorAll("[data-status-refresh], .footer-actions button, [data-alert-action]").forEach((btn) => {
      btn.disabled = !!app.busy;
    });

    if (app.modal) updateRatingControls();
    if (app.postState) updatePostControls();
  }

  function setActionHint(text) {
    const hint = document.getElementById("action-hint");
    if (hint) hint.textContent = text;
  }

  /* ---------------------------------------------------------------------
   * Welcome / Gate screen
   * ------------------------------------------------------------------ */

  function loadSavedParticipant() {
    try {
      const code = window.localStorage.getItem(PARTICIPANT_STORAGE_KEY);
      if (!code) return null;
      if (/^[PR]\d{3}$/.test(code)) return code;
      window.localStorage.removeItem(PARTICIPANT_STORAGE_KEY);
      return null;
    } catch (_) {
      return null;
    }
  }

  function saveParticipant(code) {
    try {
      window.localStorage.setItem(PARTICIPANT_STORAGE_KEY, code);
    } catch (_) {
      // Optional.
    }
  }

  function clearSavedParticipant() {
    try {
      window.localStorage.removeItem(PARTICIPANT_STORAGE_KEY);
    } catch (_) {
      // Ignore.
    }
  }

  function renderLoading() {
    const t = L();
    app.screen = "loading";
    app.status = null;
    setPractice(false);
    clearAlert();
    renderHeader();
    renderFooter();
    clear(els.main);
    els.main.append(h("div", { class: "center-card", role: "status", "aria-live": "polite" }, [
      h("p", { class: "eyebrow", text: t.loadingEyebrow }),
      h("h2", { text: t.loadingTitle }),
      h("p", { text: t.loadingDesc(app.participant || "") }),
    ]));
    focusMainSoon();
  }

  function renderGate(options) {
    const opts = options || {};
    const t = L();
    if (!opts.preserveDraft) {
      app.gateDraft = {
        code: opts.code || "",
        consent: false,
        errorKey: opts.errorKey || null,
        errorText: opts.error || "",
      };
    }

    app.screen = "gate";
    app.participant = null;
    app.status = null;
    app.postState = null;
    app.justPosted = false;
    app.lastRoundKey = null;
    app.locks = { round: false, rating: false, post: false };
    app.decision = emptyDecision(null);
    resetTimerForRound(null);
    closeModal({ restoreFocus: false });
    setPractice(false);
    clearAlert();
    renderHeader();
    renderFooter();
    clear(els.main);

    const overviewStrip = h("div", { class: "overview-strip" }, t.overviewItems.map((item) =>
      h("div", { class: "overview-item" }, [
        h("strong", { text: item.title }),
        h("span", { text: item.desc }),
      ])
    ));

    const guideGrid = h("div", { class: "actions-guide-grid" }, t.guideActions.map((item) =>
      h("div", { class: "guide-tile" }, [
        h("strong", { text: item.title }),
        h("p", { text: item.desc }),
      ])
    ));

    const consentCheckbox = h("input", {
      id: "consent-check",
      name: "consent",
      type: "checkbox",
    });
    consentCheckbox.checked = !!app.gateDraft.consent;

    const input = h("input", {
      id: "participant-code",
      name: "participant",
      class: "code-input",
      type: "text",
      autocomplete: "off",
      spellcheck: "false",
      placeholder: t.codePlaceholder,
      value: app.gateDraft.code,
      "aria-describedby": "participant-hint participant-error",
    });

    const displayedError = app.gateDraft.errorKey
      ? t[app.gateDraft.errorKey]
      : app.gateDraft.errorText;

    const errorEl = h("p", {
      id: "participant-error",
      class: "form-error",
      role: "alert",
      text: displayedError || "",
      hidden: !displayedError,
    });

    const submitBtn = h("button", {
      type: "submit",
      id: "gate-submit",
      class: "btn-primary",
      text: t.btnEnterStudy,
    });

    const form = h("form", { id: "gate-form", class: "gate-form", novalidate: "" }, [
      h("label", { class: "consent-box", for: "consent-check" }, [
        consentCheckbox,
        h("span", { text: t.consentLabel }),
      ]),
      h("div", { class: "code-entry-row" }, [
        h("div", { class: "code-field" }, [
          h("label", { for: "participant-code", class: "field-label", text: t.codeLabel }),
          h("div", { class: "code-row" }, [input, submitBtn]),
          h("p", { id: "participant-hint", class: "hint", text: t.codeHint }),
        ]),
      ]),
      errorEl,
    ]);

    consentCheckbox.addEventListener("change", () => {
      app.gateDraft.consent = consentCheckbox.checked;
      if (consentCheckbox.checked && app.gateDraft.errorKey === "errConsentRequired") {
        app.gateDraft.errorKey = null;
        errorEl.hidden = true;
        errorEl.textContent = "";
      }
    });

    input.addEventListener("input", () => {
      const caret = input.selectionStart;
      input.value = input.value.toUpperCase();
      app.gateDraft.code = input.value;
      if (caret !== null) {
        try {
          input.setSelectionRange(caret, caret);
        } catch (_) {
          // Ignore.
        }
      }
      if (!errorEl.hidden) {
        app.gateDraft.errorKey = null;
        app.gateDraft.errorText = "";
        errorEl.hidden = true;
        errorEl.textContent = "";
        input.removeAttribute("aria-invalid");
      }
    });

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const curT = L();
      const normalized = input.value.trim().toUpperCase();
      input.value = normalized;
      app.gateDraft.code = normalized;
      app.gateDraft.consent = consentCheckbox.checked;

      if (!consentCheckbox.checked) {
        app.gateDraft.errorKey = "errConsentRequired";
        app.gateDraft.errorText = "";
        errorEl.textContent = curT.errConsentRequired;
        errorEl.hidden = false;
        consentCheckbox.focus();
        return;
      }
      if (!/^[PR]\d{3}$/.test(normalized)) {
        app.gateDraft.errorKey = "errCodeInvalid";
        app.gateDraft.errorText = "";
        errorEl.textContent = curT.errCodeInvalid;
        errorEl.hidden = false;
        input.setAttribute("aria-invalid", "true");
        input.focus();
        return;
      }
      beginGateLoading(normalized);
    });

    const card = h("section", { class: "gate-card", "aria-labelledby": "gate-title" }, [
      h("div", { class: "gate-header" }, [
        h("p", { class: "eyebrow", text: t.gateEyebrow }),
        h("h2", { id: "gate-title", text: t.gateTitle }),
        h("p", { text: t.gateLead }),
      ]),
      overviewStrip,
      h("div", { class: "actions-guide" }, [
        h("h3", { text: t.guideHeading }),
        guideGrid,
      ]),
      form,
    ]);

    els.main.append(h("div", { class: "gate-wrap" }, card));
    if (!opts.preserveDraft) {
      window.setTimeout(() => {
        try {
          input.focus();
        } catch (_) {
          // Ignore.
        }
      }, 0);
    }
  }

  function beginGateLoading(code) {
    if (app.busy) return;
    app.participant = code;
    saveParticipant(code);
    renderLoading();
    loadStatusFor(code);
  }

  async function loadStatusFor(code) {
    if (app.busy) return;
    beginBusy("status");
    try {
      const raw = await api(
        API.status,
        () => ({ participant: code, ui_lang: app.lang }),
        { attempts: 2, safe: true }
      );
      endBusy();
      applyStatus(raw);
    } catch (err) {
      endBusy();
      renderGate({ error: errorMessage(err), code });
    }
  }

  /* ---------------------------------------------------------------------
   * Balanced 2-Column Round Screen (identical geometry across C1 & C2)
   * ------------------------------------------------------------------ */

  function renderReadyCard(status) {
    const t = L();
    const nRounds = status.n_rounds || 14;
    const limitSec = Math.round(currentTimeLimitSec());
    const isBelief = status.condition === "C2";
    const condLabel = isBelief ? t.readyCondC2 : t.readyCondC1;

    if (status.state === "block_rating") {
      els.main.append(h("div", { class: "ready-wrap" }, [
        h("section", { class: "center-card ready-card", id: "ready-card" }, [
          h("h2", { text: t.readyBlockRatingTitle }),
          h("p", { text: t.readyBlockRatingDesc }),
        ]),
      ]));
      return;
    }

    const eyebrowText = status.practice
      ? t.readyEyebrowPractice
      : t.readyEyebrowScored(
          (status.block_index !== null && status.block_index >= 0 ? status.block_index : 0) + 1,
          status.n_blocks || 4,
          status.block_round || 1,
          status.block_size || 3
        );

    const toastNode = buildTransitionToast(status);
    const startBtn = h("button", {
      type: "button",
      id: "start-round",
      class: "btn-primary btn-start-prominent",
      text: t.btnStartRound,
    });
    startBtn.addEventListener("click", onStartRound);

    const cardChildren = [];
    if (toastNode) {
      cardChildren.push(h("div", { class: "ready-toast" }, [toastNode]));
    }
    cardChildren.push(
      h("p", { class: "eyebrow", text: eyebrowText }),
      h("h2", { id: "ready-title", text: t.readyTitle(status.round, nRounds, condLabel) }),
      h("div", { class: "ready-meta" }, [
        h("span", {
          class: `tag ${isBelief ? "tag--belief" : "tag--muted"}`,
          text: condLabel,
        }),
        h("span", { class: "tag", text: t.readyTimeChip(limitSec) }),
      ]),
      h("p", { class: "ready-lead", text: t.readyLead(limitSec) }),
      h("div", { class: "ready-actions" }, [startBtn])
    );

    els.main.append(h("div", { class: "ready-wrap" }, [
      h("section", {
        class: "center-card ready-card",
        id: "ready-card",
        "aria-labelledby": "ready-title",
      }, cardChildren),
    ]));
  }

  function renderRoundScreen(status) {
    if (app.decision.round !== status.round) {
      app.decision = emptyDecision(status.round);
    }
    clear(els.main);

    if (status.state !== "active" || !status.started) {
      // Pre-start blinding: render ONLY the Ready Card (zero stimulus <img>, height, feedback, or panel).
      renderReadyCard(status);
      return;
    }

    const leftCol = h("div", { class: "col-left" }, [
      buildVisualSceneCard(status),
    ]);
    const rightCol = h("div", { class: "col-right" }, [
      buildEvidenceCard(status),
      buildDecisionPanel(status),
    ]);

    els.main.append(h("div", { class: "round-grid" }, [leftCol, rightCol]));
  }

  function buildVisualSceneCard(status) {
    const t = L();
    const scene = status.scene;
    const card = h("article", {
      class: "card card--stretch",
      "aria-labelledby": "scene-card-title",
    });

    const head = h("div", { class: "card-head" }, [
      h("div", {}, [
        h("h2", { id: "scene-card-title", text: t.sceneCardTitle }),
        h("p", { text: t.sceneCardSub }),
      ]),
      h("span", { class: "tag", text: t.sceneTag }),
    ]);

    const body = h("div", { class: "card-body" });

    // Real rendered MuJoCo oblique tabletop visual stimulus (16:9)
    const stimUrl = status.stimulus_url || (scene ? scene.stimulus_url : null);
    const frame = h("div", { class: "stimulus-frame" });
    if (stimUrl) {
      const fallback = h("div", { class: "stimulus-fallback", text: t.sceneImgLoading, hidden: true });
      const img = h("img", {
        id: "stimulus-img",
        class: "stimulus-img",
        src: stimUrl,
        alt: t.sceneImgAlt,
        decoding: "async",
      });
      img.addEventListener("error", () => {
        img.hidden = true;
        fallback.textContent = t.sceneImgError;
        fallback.hidden = false;
      });
      frame.append(img, fallback);
    } else {
      frame.append(h("div", { class: "stimulus-fallback", text: t.sceneImgError }));
    }

    const heightNum = scene && scene.displayed_height_mm !== null
      ? `${fmt(scene.displayed_height_mm, 0)} mm`
      : "—";

    const figure = h("figure", { class: "stimulus-figure" }, [
      frame,
      h("figcaption", { class: "stimulus-caption" }, [
        h("span", { text: t.sceneCaption }),
        h("span", { class: "height-badge", text: `${t.heightBadgeLabel} ${heightNum}` }),
      ]),
    ]);
    body.append(figure);

    if (scene) {
      const stageText = stageLabel(scene.failure_stage, false);
      const heightVal = h("span", {
        class: "fact-value",
        text: scene.displayed_height_mm === null ? "—" : fmt(scene.displayed_height_mm, 1),
      });
      if (scene.displayed_height_mm !== null) heightVal.append(h("small", { text: "mm" }));

      body.append(h("div", { class: "fact-strip" }, [
        h("div", { class: "fact" }, [
          h("span", { class: "fact-label", text: t.factStage }),
          h("span", { class: "fact-value", text: stageText }),
        ]),
        h("div", { class: "fact" }, [
          h("span", { class: "fact-label", text: t.factHeight }),
          heightVal,
        ]),
      ]));

      const fbText = (app.lang === "zh" ? scene.feedback_zh : scene.feedback)
        || scene.feedback
        || scene.feedback_zh
        || t.feedbackEmpty;

      body.append(h("section", { class: "feedback-block" }, [
        h("h3", { text: t.feedbackHeading }),
        h("blockquote", { class: "feedback", id: "round-feedback", text: fbText }),
      ]));

      const sourceText = scene.source_xy
        ? `(${fmt(scene.source_xy[0], 2)}, ${fmt(scene.source_xy[1], 2)}) m`
        : "—";
      const targetText = scene.target_xy
        ? `(${fmt(scene.target_xy[0], 2)}, ${fmt(scene.target_xy[1], 2)}) m`
        : "—";
      const params = [
        [t.paramLabels.source, sourceText],
        [t.paramLabels.target, targetText],
        [t.paramLabels.table, scene.table_z_m === null ? "—" : `${fmt(scene.table_z_m, 2)} m`],
        [t.paramLabels.barrier, scene.barrier_m === null ? "—" : `${fmt(scene.barrier_m, 3)} m`],
        [t.paramLabels.mass, scene.mass_scale === null ? "—" : `${fmt(scene.mass_scale, 1)}×`],
        [t.paramLabels.friction, scene.friction === null ? "—" : fmt(scene.friction, 3)],
      ];
      const dl = h("dl", { class: "param-grid" });
      for (const [label, value] of params) {
        dl.append(h("div", { class: "param" }, [
          h("dt", { text: label }),
          h("dd", { text: value }),
        ]));
      }
      body.append(h("section", { class: "params-block" }, [
        h("h3", { text: t.paramsHeading }),
        dl,
      ]));
    }

    card.append(head, body);
    return card;
  }

  function buildEvidenceCard(status) {
    const t = L();
    const isBelief = status.condition === "C2";
    const card = h("article", {
      class: "card evidence-card",
      "aria-labelledby": "evidence-card-title",
    });

    const head = h("div", { class: "card-head" }, [
      h("div", {}, [
        h("h2", { id: "evidence-card-title", text: isBelief ? t.c2Title : t.c1Title }),
        h("p", { text: isBelief ? t.c2Sub : t.c1Sub }),
      ]),
      h("span", {
        class: `tag ${isBelief ? "tag--belief" : "tag--muted"}`,
        text: isBelief ? t.c2Tag : t.c1Tag,
      }),
    ]);

    const body = h("div", { class: "card-body" });

    if (!isBelief) {
      // C1 Baseline: clean failure summary + matching-height neutral placeholder
      const scene = status.scene;
      const stageText = scene ? stageLabel(scene.failure_stage, false) : t.notReported;
      const heightText = scene && scene.displayed_height_mm !== null
        ? `${fmt(scene.displayed_height_mm, 1)} mm`
        : "—";

      body.append(h("div", { class: "c1-summary" }, [
        h("div", { class: "fact-strip" }, [
          h("div", { class: "fact" }, [
            h("span", { class: "fact-label", text: t.factStage }),
            h("span", { class: "fact-value", text: stageText }),
          ]),
          h("div", { class: "fact" }, [
            h("span", { class: "fact-label", text: t.factHeight }),
            h("span", { class: "fact-value", text: heightText }),
          ]),
        ]),
        h("div", { class: "c1-placeholder" }, [
          h("strong", { text: t.c1BoxTitle }),
          h("span", { text: t.c1BoxDesc }),
          h("strong", { text: t.c1NoticeTitle, style: { marginTop: "8px" } }),
          h("span", { text: t.c1NoticeDesc }),
        ]),
      ]));
    } else if (!status.panel) {
      body.append(h("div", { class: "c1-placeholder" }, [
        h("strong", { text: t.c2UnavailableTitle }),
        h("span", { text: t.c2UnavailableDesc }),
      ]));
    } else {
      // C2 Belief View: 4-stage PoF + uncertainty, 70-82 mm gauge, neutral counterfactual deltas, objective notes
      const panel = status.panel;
      const scale = probabilityScale(panel.stage_pof);

      const pofRows = STAGE_KEYS.map((key) => buildPofRow(
        stageLabel(key, true),
        panel.stage_pof ? panel.stage_pof[key] : null,
        panel.stage_uncertainty ? panel.stage_uncertainty[key] : null,
        scale
      ));

      body.append(h("section", { class: "panel-section" }, [
        h("div", { class: "panel-heading" }, [
          h("h3", { text: t.pofHeading }),
          h("span", { class: "panel-hint", text: t.pofHint }),
        ]),
        h("div", { class: "pof-list", role: "group", "aria-label": t.pofHeading }, pofRows),
      ]));

      const rawBand = panel.band_mm && panel.band_mm.length === 2 ? panel.band_mm : [70, 82];
      const lo = Math.min(rawBand[0], rawBand[1]);
      const hi = Math.max(rawBand[0], rawBand[1]);

      body.append(h("section", { class: "panel-section" }, [
        h("div", { class: "panel-heading" }, [
          h("h3", { text: t.bandHeading }),
          h("span", { class: "panel-hint", text: t.bandHint(fmt(lo, 0), fmt(hi, 0)) }),
        ]),
        buildHeightGauge(panel, status.scene, lo, hi),
      ]));

      const cfRealign = panel.cf && panel.cf.REALIGN !== undefined
        ? panel.cf.REALIGN
        : panel.realign_delta;
      const cfRepick = panel.cf && panel.cf.REPICK !== undefined
        ? panel.cf.REPICK
        : panel.repick_delta;

      body.append(h("section", { class: "panel-section" }, [
        h("div", { class: "panel-heading" }, [
          h("h3", { text: t.deltaHeading }),
          h("span", { class: "panel-hint", text: t.deltaHint }),
        ]),
        h("div", { class: "deltas" }, [
          buildDeltaTile(t.deltaRealign, cfRealign, t.deltaSub),
          buildDeltaTile(t.deltaRepick, cfRepick, t.deltaSub),
        ]),
        h("p", { class: "delta-caution", id: "delta-caution", text: t.deltaCaution }),
      ]));

      const noteText = (app.lang === "zh" ? panel.notes_zh : panel.notes)
        || panel.notes
        || panel.notes_zh;
      if (noteText) {
        body.append(h("section", { class: "panel-section" }, [
          h("div", { class: "panel-heading" }, [
            h("h3", { text: t.notesHeading }),
          ]),
          h("p", { class: "notes", id: "belief-notes", text: noteText }),
        ]));
      }
    }

    card.append(head, body);
    return card;
  }

  function buildPofRow(label, value, uncertainty, scale) {
    const pct = probabilityPercent(value, scale);
    const stdVal = toNumber(uncertainty);
    const stdText = stdVal === null ? "± —" : `± ${fmtFixed(stdVal, 2)}`;

    let track;
    let pctText;
    if (pct === null) {
      track = h("div", { class: "pof-track pof-track--empty" }, [
        h("span", { text: L().notReported }),
      ]);
      pctText = "—";
    } else {
      const fill = h("span", { class: "pof-fill" });
      fill.style.width = `${pct}%`;
      track = h("div", {
        class: "pof-track",
        role: "progressbar",
        "aria-label": `${label} ${L().pofHeading}`,
        "aria-valuemin": "0",
        "aria-valuemax": "100",
        "aria-valuenow": fmt(pct, 0),
      }, [fill]);
      pctText = `${Math.round(pct)}%`;
    }

    return h("div", { class: "pof-row" }, [
      h("span", { class: "pof-label", text: label }),
      track,
      h("div", { class: "pof-metrics" }, [
        h("span", { class: "pof-pct", text: pctText }),
        h("span", { class: "pof-std", text: stdText }),
      ]),
    ]);
  }

  function buildHeightGauge(panel, scene, lo, hi) {
    const t = L();
    const clampedLo = Math.max(HEIGHT_MIN, Math.min(HEIGHT_MAX, lo));
    const clampedHi = Math.max(clampedLo + 1, Math.min(HEIGHT_MAX, hi));
    const height = panel.height_mm !== null
      ? panel.height_mm
      : (scene ? scene.displayed_height_mm : null);

    const bandLeft = ((clampedLo - HEIGHT_MIN) / (HEIGHT_MAX - HEIGHT_MIN)) * 100;
    const bandWidth = ((clampedHi - clampedLo) / (HEIGHT_MAX - HEIGHT_MIN)) * 100;
    const markerLeft = height === null
      ? null
      : Math.max(0, Math.min(100, ((height - HEIGHT_MIN) / (HEIGHT_MAX - HEIGHT_MIN)) * 100));

    let relNote = "";
    if (height !== null) {
      if (height < HEIGHT_MIN || height > HEIGHT_MAX) relNote = t.bandOutsideScale;
      else if (height < lo) relNote = t.bandBelowNote(fmt(lo, 0), fmt(hi, 0));
      else if (height > hi) relNote = t.bandAboveNote(fmt(lo, 0), fmt(hi, 0));
      else relNote = t.bandInsideNote(fmt(lo, 0), fmt(hi, 0));
    }

    const heightMain = h("span", {
      class: "height-main",
      text: height === null ? "—" : fmt(height, 1),
    });
    if (height !== null) heightMain.append(h("small", { text: "mm" }));

    const bandEl = h("div", { class: "ribbon-band", "aria-hidden": "true" });
    bandEl.style.left = `${bandLeft}%`;
    bandEl.style.width = `${bandWidth}%`;

    const markerEl = h("div", { class: "ribbon-marker", "aria-hidden": "true" });
    if (markerLeft !== null) {
      markerEl.style.left = `${markerLeft}%`;
      markerEl.append(h("span", {
        class: "ribbon-marker-label",
        text: `${fmt(height, 0)} mm`,
      }));
    }

    const bandAxisLabel = h("span", {
      class: "ribbon-axis-band",
      text: t.bandAxis(fmt(lo, 0), fmt(hi, 0)),
    });
    bandAxisLabel.style.left = `${bandLeft + bandWidth / 2}%`;

    const ribbon = h("div", {
      class: "ribbon",
      role: "img",
      "aria-label": `${height === null ? t.notReported : fmt(height, 1) + " mm"} · ${t.bandHint(fmt(lo, 0), fmt(hi, 0))}`,
    }, [
      h("div", { class: "ribbon-track", "aria-hidden": "true" }),
      bandEl,
      markerLeft !== null ? markerEl : null,
      h("div", { class: "ribbon-axis", "aria-hidden": "true" }, [
        h("span", { text: "50 mm" }),
        h("span", { text: "120 mm" }),
      ]),
      bandAxisLabel,
    ]);

    return h("div", { class: "height-block" }, [
      h("div", { class: "height-top" }, [
        heightMain,
        h("span", { class: "height-note", text: relNote }),
      ]),
      ribbon,
    ]);
  }

  function buildDeltaTile(label, value, sub) {
    return h("div", { class: "delta" }, [
      h("div", { class: "delta-meta" }, [
        h("div", { class: "delta-label", text: label }),
        h("div", { class: "delta-note", text: sub }),
      ]),
      h("div", { class: "delta-value", text: fmtSigned(value) }),
    ]);
  }

  function buildDecisionPanel(status) {
    const t = L();
    const ready = status.state === "ready";
    const active = status.state === "active";

    let hint = t.hintBlockRating;
    if (ready) hint = t.hintReady;
    else if (active) hint = t.hintActive;

    const toastNode = buildTransitionToast(status);

    const headRight = h("div", { class: "decision-head-right" });
    if (ready) {
      const startBtn = h("button", {
        type: "button",
        id: "start-round",
        class: "btn-primary btn-small",
        text: t.btnStartRound,
      });
      startBtn.addEventListener("click", onStartRound);
      headRight.append(startBtn);
    }

    headRight.append(h("div", {
      class: "timer",
      id: "timer-box",
      role: "timer",
      "aria-live": "off",
    }, [
      h("span", { class: "timer-label", id: "timer-label", text: t.timerLimit }),
      h("span", { class: "timer-value", id: "timer-value", text: "01:30" }),
    ]));

    const head = h("div", { class: "decision-head" }, [
      h("div", { class: "decision-title-group" }, [
        h("div", { class: "decision-title-row" }, [
          h("h2", { id: "decision-title", text: t.decisionTitle }),
          toastNode,
        ]),
        h("p", { class: "action-hint", id: "action-hint", text: hint }),
      ]),
      headRight,
    ]);

    const actionButtons = h("div", {
      class: "action-buttons",
      role: "group",
      "aria-labelledby": "decision-title",
    });

    for (const choice of ACTION_CHOICES) {
      const meta = t.actions[choice];
      const selected = app.decision.choice === choice;
      const btn = h("button", {
        type: "button",
        class: `action-btn${selected ? " is-selected" : ""}`,
        "data-choice": choice,
        "aria-pressed": selected ? "true" : "false",
      }, [
        h("span", { class: "action-btn-main", text: meta.main }),
        h("span", { class: "action-btn-sub", text: meta.sub }),
      ]);
      btn.disabled = true;
      btn.addEventListener("click", () => onSelectChoice(choice));
      actionButtons.append(btn);
    }

    const confVal = clampInt(app.decision.confidence, 0, 100);
    const confInput = h("input", {
      type: "range",
      id: "confidence",
      min: "0",
      max: "100",
      step: "1",
      value: String(confVal),
      "aria-describedby": "confidence-scale",
    });
    const confOut = h("output", {
      class: "confidence-value",
      id: "confidence-value",
      for: "confidence",
      text: `${confVal}%`,
    });
    confInput.addEventListener("input", () => {
      app.decision.confidence = clampInt(confInput.value, 0, 100);
      confOut.textContent = `${app.decision.confidence}%`;
      updateSelectionSummary();
    });

    const confRow = h("div", { class: "confidence-row" }, [
      h("div", { class: "confidence-label" }, [
        h("label", { for: "confidence", text: t.confidenceLabel }),
        h("span", { text: t.confidenceSub }),
      ]),
      h("div", { class: "confidence-control" }, [
        confInput,
        h("div", { class: "scale", id: "confidence-scale" }, [
          h("span", { text: t.confidenceLow }),
          h("span", { text: t.confidenceHigh }),
        ]),
      ]),
      confOut,
    ]);

    const selectionSummary = h("div", {
      class: "selection-status",
      id: "selection-status",
      "aria-live": "polite",
    });

    const submitBtn = h("button", {
      type: "button",
      id: "submit-choice",
      class: "btn-primary",
      text: t.btnSubmitChoice,
    });
    submitBtn.disabled = true;
    submitBtn.addEventListener("click", onSubmitChoice);

    const submitRow = h("div", { class: "decision-submit-row" }, [
      selectionSummary,
      submitBtn,
    ]);

    const panel = h("section", {
      class: "decision-card",
      "aria-labelledby": "decision-title",
    }, [head, actionButtons, confRow, submitRow]);

    window.setTimeout(updateSelectionSummary, 0);
    return panel;
  }

  function buildTransitionToast(status) {
    if (status.state !== "ready") return null;
    const t = L();
    if (status.last_block_rating_summary && status.last_block_rating_summary.recorded) {
      const bNum = status.last_block_rating_summary.block_index + 1;
      return h("span", { class: "round-toast-inline", role: "status", text: `✓ ${t.toastBlockSaved(bNum)}` });
    }
    if (status.last_round_summary && status.last_round_summary.recorded) {
      const lr = status.last_round_summary;
      const msg = lr.timed_out
        ? t.toastRoundTimeout(lr.round)
        : t.toastRoundRecorded(lr.round);
      return h("span", { class: "round-toast-inline", role: "status", text: `✓ ${msg}` });
    }
    return null;
  }

  function onSelectChoice(choice) {
    const status = app.status;
    if (!status || status.state !== "active" || app.busy || app.locks.round) return;
    if (!ACTION_CHOICES.includes(choice)) return;
    const elapsedS = Number(roundElapsedSec().toFixed(4));
    const history = Array.isArray(app.decision.choiceHistory)
      ? app.decision.choiceHistory
      : (app.decision.choiceHistory = []);
    const prevAction = history.length ? history[history.length - 1].action : null;
    if (prevAction !== choice) {
      history.push({ action: choice, elapsed_s: elapsedS });
    }
    if (app.decision.initialChoice === null) {
      app.decision.initialChoice = choice;
      app.decision.initialChoiceTimeS = elapsedS;
    }
    app.decision.choice = choice;
    saveInitialDecision(app.participant, app.decision);
    document.querySelectorAll("[data-choice]").forEach((btn) => {
      const isSel = btn.getAttribute("data-choice") === choice;
      btn.classList.toggle("is-selected", isSel);
      btn.setAttribute("aria-pressed", isSel ? "true" : "false");
    });
    updateSelectionSummary();
    updateAllControls();
  }

  function updateSelectionSummary() {
    const el = document.getElementById("selection-status");
    if (!el) return;
    const t = L();
    if (!app.decision.choice) {
      el.textContent = t.selectionNone;
    } else {
      const label = t.actions[app.decision.choice].main;
      el.textContent = t.selectionReady(label, clampInt(app.decision.confidence, 0, 100));
    }
  }

  /* ---------------------------------------------------------------------
   * Status routing
   * ------------------------------------------------------------------ */

  function applyStatus(raw, options) {
    const opts = options || {};
    const status = sanitizeStatus(raw);
    const previousScreen = app.screen;
    app.status = status;
    app.locks = { round: false, rating: false, post: false };
    if (status.state !== "complete") {
      app.justPosted = false;
      app.postState = null;
    }
    clearAlert();
    setPractice(!!status.practice && status.state !== "complete");

    if (status.state !== "active" && status.last_round_summary && status.last_round_summary.round) {
      clearInitialDecision(app.participant, status.last_round_summary.round);
    }
    if (status.state === "complete") {
      stopTimerHandle();
      closeModal({ restoreFocus: false });
      if (app.justPosted || status.post_done === true) {
        app.screen = "complete";
        app.postState = null;
        renderHeader();
        renderFooter();
        renderCompleteScreen();
      } else if (previousScreen === "post" && app.postState) {
        app.screen = "post";
        renderHeader();
        renderFooter();
        updateAllControls();
      } else {
        app.screen = "post";
        renderHeader();
        renderFooter();
        renderPostScreen({ preserveState: false });
      }
      return;
    }

    const needModal = status.state === "block_rating" && status.block_rating !== null;
    const preserveModal = !!app.modal
      && needModal
      && app.modal.blockIndex === status.block_rating.block_index;
    if (!preserveModal) closeModal({ restoreFocus: false });

    app.screen = "round";
    renderHeader();
    renderFooter();
    renderRoundScreen(status);
    paintTimerForState();

    if (status.state === "active") {
      startTimer(status.remaining_sec, { justStarted: !!opts.justStarted });
    } else {
      stopTimerHandle();
      if (status.state === "ready" && app.timer.round !== status.round) {
        resetTimerForRound(status.round);
        paintTimerForState();
      }
      updateAllControls();
    }

    if (needModal) {
      openBlockRatingModal(status.block_rating, status.round);
    } else {
      const key = `${status.round}:${status.state}`;
      if (app.lastRoundKey !== key) {
        app.lastRoundKey = key;
        if (status.state === "ready") {
          announce(L().announceRoundReady(status.round, status.n_rounds || 14));
        } else if (status.state === "active") {
          announce(L().announceRoundStart(status.round));
        }
        focusMainSoon();
      }
    }
    updateAllControls();
  }

  /* ---------------------------------------------------------------------
   * Round actions: start, submit choice, timeout, refresh
   * ------------------------------------------------------------------ */

  async function onStartRound() {
    const status = app.status;
    if (!status || status.state !== "ready" || app.busy) return;
    beginBusy("start");
    try {
      const raw = await api(
        API.start,
        () => ({
          participant: app.participant,
          round: status.round,
          request_id: newRequestId("start"),
          ui_lang: app.lang,
        }),
        { attempts: 2, safe: true }
      );
      const next = sanitizeStatus(raw);
      endBusy();
      if (next.state === "ready") {
        showAlert(L().errRoundNotStarted, [
          { label: L().btnRefresh, onClick: refreshStatusManual },
        ], { blocking: true });
        return;
      }
      applyStatus(raw, { justStarted: true });
    } catch (err) {
      endBusy();
      showAlert(errorMessage(err), [
        { label: L().btnTryAgain, onClick: onStartRound },
        { label: L().btnCheckStatus, onClick: refreshStatusManual },
      ], { blocking: true });
    }
  }

  async function onSubmitChoice() {
    const status = app.status;
    const finalChoice = app.decision.choice;
    if (!status || status.state !== "active" || app.busy || app.locks.round) return;
    if (!finalChoice || !ACTION_CHOICES.includes(finalChoice)) return;

    if (app.timer.fired || currentRemaining() <= 0) {
      if (!app.timer.fired) tickTimer();
      return;
    }

    const confidence = clampInt(app.decision.confidence, 0, 100);
    const round = status.round;
    const rawSubmitS = Number(roundElapsedSec().toFixed(4));
    const initialChoice = app.decision.initialChoice || finalChoice;
    const initialDecisionTimeS = app.decision.initialChoiceTimeS !== null
      ? Number(app.decision.initialChoiceTimeS.toFixed(4))
      : rawSubmitS;
    const submitTimeS = Number(Math.max(rawSubmitS, initialDecisionTimeS).toFixed(4));
    const choiceHistory = Array.isArray(app.decision.choiceHistory) && app.decision.choiceHistory.length
      ? app.decision.choiceHistory.map((entry) => ({
          action: entry.action,
          elapsed_s: entry.elapsed_s,
        }))
      : [{ action: initialChoice, elapsed_s: initialDecisionTimeS }];
    const choiceChanges = Math.max(0, choiceHistory.length - 1);

    stopTimerHandle();
    app.timer.last = currentRemaining();
    paintTimerForState();
    beginBusy("choose");
    setActionHint(L().hintSubmitting);

    try {
      const raw = await api(
        API.choose,
        () => ({
          participant: app.participant,
          round,
          request_id: newRequestId("choose"),
          choice: finalChoice,
          final_choice: finalChoice,
          initial_choice: initialChoice,
          first_choice: initialChoice,
          initial_decision_time_s: initialDecisionTimeS,
          submit_time_s: submitTimeS,
          choice_changes: choiceChanges,
          choice_history: choiceHistory,
          confidence,
          ui_lang: app.lang,
        }),
        { attempts: 1 }
      );
      const next = sanitizeStatus(raw);
      endBusy();
      clearAlert();
      if (next.state !== "active" || next.round !== round) {
        clearInitialDecision(app.participant, round);
      }
      applyStatus(raw);
      if (next.state === "active" && next.round === round) {
        showAlert(L().errChoiceNotRecorded, [], { blocking: false });
      }
    } catch (err) {
      endBusy();
      if (isDefinitive(err)) {
        app.locks.round = true;
        showAlert(errorMessage(err), [
          { label: L().btnCheckStatus, onClick: refreshStatusManual },
        ], { blocking: true });
        updateAllControls();
        return;
      }
      await reconcileChooseAfterError(err, round);
    }
  }

  async function reconcileChooseAfterError(originalError, round) {
    beginBusy("reconcile");
    try {
      const raw = await fetchStatusRaw();
      const next = sanitizeStatus(raw);
      endBusy();
      if (next.round !== round || next.state !== "active") {
        clearInitialDecision(app.participant, round);
      }
      applyStatus(raw);
      if (next.round === round && next.state === "active") {
        showAlert(`${errorMessage(originalError)} ${L().errChoiceNotRecorded}`, [], { blocking: false });
      } else {
        clearAlert();
      }
    } catch (_) {
      endBusy();
      app.locks.round = true;
      showAlert(`${errorMessage(originalError)} ${L().errReconcileChoose}`, [
        { label: L().btnCheckStatus, onClick: refreshStatusManual },
      ], { blocking: true });
      updateAllControls();
    }
  }

  async function sendTimeout(options) {
    const opts = options || {};
    const status = app.status;
    if (!status || status.state !== "active" || status.round === null || app.busy) return;
    if (app.timer.requested && !opts.retry) return;

    app.timer.requested = true;
    beginBusy("timeout");
    setActionHint(L().hintTimeUp);

    try {
      const raw = await api(
        API.timeout,
        () => ({
          participant: app.participant,
          round: status.round,
          request_id: newRequestId("timeout"),
          ui_lang: app.lang,
        }),
        { attempts: 1 }
      );
      const next = sanitizeStatus(raw);
      endBusy();
      clearAlert();
      applyStatus(raw);
      if (next.state === "active" && next.round === status.round && app.timer.fired) {
        showAlert(L().errTimeoutStillActive, [
          { label: L().btnRetryTimeout, onClick: () => sendTimeout({ retry: true }) },
        ], { blocking: true });
      }
    } catch (err) {
      endBusy();
      await reconcileTimeoutAfterError(err, status.round);
    }
  }

  async function reconcileTimeoutAfterError(originalError, round) {
    beginBusy("reconcile");
    try {
      const raw = await fetchStatusRaw();
      const next = sanitizeStatus(raw);
      endBusy();
      applyStatus(raw);
      if (next.round === round && next.state === "active" && app.timer.fired) {
        showAlert(`${errorMessage(originalError)} ${L().errTimeoutStillActive}`, [
          { label: L().btnRetryTimeout, onClick: () => sendTimeout({ retry: true }) },
          { label: L().btnCheckStatus, onClick: refreshStatusManual },
        ], { blocking: true });
      }
    } catch (_) {
      endBusy();
      showAlert(`${errorMessage(originalError)} ${L().errTimeoutStillActive}`, [
        { label: L().btnRetryTimeout, onClick: () => sendTimeout({ retry: true }) },
        { label: L().btnCheckStatus, onClick: refreshStatusManual },
      ], { blocking: true });
      updateAllControls();
    }
  }

  async function refreshStatusManual() {
    if (!app.participant || app.busy) return;
    if (app.screen === "post") {
      if (app.postState) checkPostStatus();
      return;
    }
    beginBusy("status");
    try {
      const raw = await fetchStatusRaw();
      endBusy();
      clearAlert();
      applyStatus(raw);
    } catch (err) {
      endBusy();
      showAlert(errorMessage(err), [
        { label: L().btnCheckStatus, onClick: refreshStatusManual },
      ], { blocking: true });
    }
  }

  /* ---------------------------------------------------------------------
   * Block-level NASA-TLX + Trust Modal (4 times total, block-end only)
   * ------------------------------------------------------------------ */

  function openBlockRatingModal(br, roundNum) {
    if (app.modal && app.modal.blockIndex === br.block_index) return;
    closeModal({ restoreFocus: false });

    const modal = {
      blockIndex: br.block_index,
      blockNumber: br.block_number,
      nBlocks: br.n_blocks,
      condition: br.condition,
      rounds: br.rounds,
      round: roundNum,
      values: new Map(),
      touched: new Set(),
      inputs: new Map(),
      root: null,
      submit: null,
      check: null,
      progress: null,
      error: null,
      errorText: "",
      saving: false,
      locked: false,
      prevFocus: document.activeElement,
      onKeydown: null,
    };
    for (const k of TLX_KEYS) modal.values.set(k, 50);
    modal.values.set("trust", 50);

    app.modal = modal;
    mountModalDom(modal);
    modal.onKeydown = (event) => trapModalFocus(event, modal);
    els.overlay.addEventListener("keydown", modal.onKeydown);
    els.overlay.hidden = false;
    setBackgroundInert(true);
    modal.root.focus();
    updateRatingControls();
  }

  function rerenderModalPreservingState() {
    const modal = app.modal;
    if (!modal) return;
    mountModalDom(modal);
    updateRatingControls();
  }

  function mountModalDom(modal) {
    const t = L();
    clear(els.overlay);
    modal.inputs = new Map();

    const roundsText = modal.rounds.length
      ? `${modal.rounds[0]}–${modal.rounds[modal.rounds.length - 1]}`
      : String(modal.round);

    const root = h("section", {
      class: "modal",
      role: "dialog",
      "aria-modal": "true",
      "aria-labelledby": "rating-title",
      "aria-describedby": "rating-subtitle",
      tabindex: "-1",
    }, [
      h("div", { class: "modal-head" }, [
        h("div", {}, [
          h("p", {
            class: "eyebrow",
            text: t.modalEyebrow(modal.blockNumber, modal.nBlocks, roundsText),
          }),
          h("h2", { id: "rating-title", text: t.modalTitle }),
          h("p", { id: "rating-subtitle", class: "modal-sub", text: t.modalSub }),
        ]),
        h("div", { class: "modal-head-right" }, [buildLangSwitcher()]),
      ]),
    ]);
    modal.root = root;

    const body = h("div", { class: "modal-body" });
    const form = h("form", { id: "rating-form", novalidate: "" });

    const tlxGrid = h("div", { class: "rating-grid" });
    for (const key of TLX_KEYS) {
      const fMeta = t.tlxFields[key];
      const slider = buildSliderRow({
        id: `rating-${key}`,
        key,
        labelText: fMeta.label,
        left: fMeta.low,
        right: fMeta.high,
        value: modal.values.get(key),
        isSet: modal.touched.has(key),
        onChange: (k, val) => {
          modal.values.set(k, val);
          modal.touched.add(k);
          setRatingError("");
          updateRatingControls();
        },
      });
      modal.inputs.set(key, slider.input);
      tlxGrid.append(slider.element);
    }

    const trustSlider = buildSliderRow({
      id: "rating-trust",
      key: "trust",
      labelText: t.trustLabel,
      left: t.trustLow,
      right: t.trustHigh,
      value: modal.values.get("trust"),
      isSet: modal.touched.has("trust"),
      onChange: (k, val) => {
        modal.values.set(k, val);
        modal.touched.add(k);
        setRatingError("");
        updateRatingControls();
      },
    });
    modal.inputs.set("trust", trustSlider.input);

    const errorEl = h("p", {
      class: "form-error",
      id: "rating-error",
      role: "alert",
      text: modal.errorText || "",
      hidden: !modal.errorText,
    });
    modal.error = errorEl;

    form.append(
      h("fieldset", { class: "form-section" }, [
        h("legend", { text: t.tlxLegend }),
        h("p", { class: "form-hint", text: t.tlxHint }),
        tlxGrid,
      ]),
      h("fieldset", { class: "form-section" }, [
        h("legend", { text: t.trustLegend }),
        h("p", { class: "form-hint", text: t.trustHint }),
        h("div", { class: "trust-row" }, trustSlider.element),
      ]),
      errorEl
    );

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      onRateSubmit();
    });
    body.append(form);

    const progress = h("p", {
      class: "modal-progress",
      id: "rating-progress",
      "aria-live": "polite",
    });
    modal.progress = progress;

    const checkBtn = h("button", {
      type: "button",
      class: "btn-secondary btn-small",
      id: "rating-check",
      text: t.btnCheckStatus,
      hidden: true,
    });
    checkBtn.addEventListener("click", checkRatingStatus);
    modal.check = checkBtn;

    const submitBtn = h("button", {
      type: "submit",
      form: "rating-form",
      id: "rating-submit",
      class: "btn-primary",
      text: t.btnSubmitRatings,
    });
    modal.submit = submitBtn;

    root.append(body, h("div", { class: "modal-foot" }, [
      progress,
      h("div", { class: "modal-actions" }, [checkBtn, submitBtn]),
    ]));
    els.overlay.append(root);
  }

  function closeModal(options) {
    const opts = options || {};
    const modal = app.modal;
    if (modal && modal.onKeydown) {
      els.overlay.removeEventListener("keydown", modal.onKeydown);
    }
    const prevFocus = modal ? modal.prevFocus : null;
    app.modal = null;
    els.overlay.hidden = true;
    clear(els.overlay);
    setBackgroundInert(false);
    if (opts.restoreFocus && prevFocus && document.contains(prevFocus)) {
      try {
        prevFocus.focus();
      } catch (_) {
        // Ignore.
      }
    }
  }

  function trapModalFocus(event, modal) {
    if (event.key !== "Tab" || !modal.root) return;
    const focusables = Array.from(modal.root.querySelectorAll(
      "button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex='-1'])"
    )).filter((node) => node.offsetParent !== null);
    if (!focusables.length) {
      event.preventDefault();
      modal.root.focus();
      return;
    }
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (event.shiftKey && (document.activeElement === first || document.activeElement === modal.root)) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  }

  function updateRatingControls() {
    const modal = app.modal;
    if (!modal) return;
    const t = L();
    const count = modal.touched.size;
    modal.progress.textContent = count === 7
      ? t.modalProgressDone
      : t.modalProgressPart(count);
    const ready = count === 7 && !modal.saving && !modal.locked && !app.busy;
    modal.submit.disabled = !ready;
    modal.submit.textContent = modal.saving ? t.btnSavingRatings : t.btnSubmitRatings;
    modal.inputs.forEach((input) => {
      input.disabled = modal.saving || modal.locked;
    });
    modal.check.hidden = !(modal.locked || !modal.error.hidden);
    modal.check.disabled = !!app.busy;
  }

  function setRatingError(message) {
    const modal = app.modal;
    if (!modal || !modal.error) return;
    modal.errorText = message || "";
    modal.error.textContent = modal.errorText;
    modal.error.hidden = !modal.errorText;
  }

  async function onRateSubmit() {
    const modal = app.modal;
    if (!modal || modal.saving || modal.locked || app.busy) return;
    if (modal.touched.size !== 7) {
      setRatingError(L().errRateIncomplete);
      return;
    }

    const tlx = {};
    for (const key of TLX_KEYS) {
      tlx[key] = clampInt(modal.values.get(key), 0, 100);
    }
    const trust = clampInt(modal.values.get("trust"), 0, 100);

    modal.saving = true;
    setRatingError("");
    updateRatingControls();
    beginBusy("rate");

    try {
      const raw = await api(
        API.rate,
        () => ({
          participant: app.participant,
          block_index: modal.blockIndex,
          condition: modal.condition,
          round: modal.round,
          request_id: newRequestId("rate"),
          tlx,
          trust,
          ui_lang: app.lang,
        }),
        { attempts: 1 }
      );
      endBusy();
      modal.saving = false;
      closeModal({ restoreFocus: false });
      clearAlert();
      applyStatus(raw);
    } catch (err) {
      endBusy();
      modal.saving = false;
      if (isDefinitive(err)) {
        setRatingError(errorMessage(err));
        updateRatingControls();
        return;
      }
      modal.locked = true;
      setRatingError(`${errorMessage(err)} ${L().errRateUnconfirmed}`);
      updateRatingControls();
      await checkRatingStatus();
    }
  }

  async function checkRatingStatus() {
    const modal = app.modal;
    if (!modal || app.busy) return;
    beginBusy("reconcile");
    try {
      const raw = await fetchStatusRaw();
      const next = sanitizeStatus(raw);
      endBusy();
      if (next.state === "block_rating"
        && next.block_rating
        && next.block_rating.block_index === modal.blockIndex) {
        modal.locked = false;
        setRatingError(L().errRateUnconfirmed);
        updateRatingControls();
      } else {
        closeModal({ restoreFocus: false });
        applyStatus(raw);
      }
    } catch (err) {
      endBusy();
      setRatingError(errorMessage(err));
      updateRatingControls();
    }
  }

  function buildSliderRow(options) {
    const t = L();
    const id = options.id;
    const key = options.key;
    const isSet = options.isSet === true;
    const val = clampInt(options.value === undefined ? 50 : options.value, 0, 100);

    const input = h("input", {
      type: "range",
      id,
      name: key,
      min: "0",
      max: "100",
      step: "1",
      value: String(val),
      "aria-describedby": `${id}-scale`,
      "aria-valuetext": isSet ? String(val) : t.sliderUnset,
    });
    const output = h("output", {
      for: id,
      class: `slider-value${isSet ? "" : " is-unset"}`,
      text: isSet ? String(val) : t.sliderUnset,
    });
    const row = h("div", {
      class: `slider-row${isSet ? " is-set" : " is-unset"}`,
    }, [
      h("div", { class: "slider-top" }, [
        h("label", { for: id, text: options.labelText }),
        output,
      ]),
      input,
      h("div", { class: "slider-scale", id: `${id}-scale` }, [
        h("span", { text: options.left || "" }),
        h("span", { text: options.right || "" }),
      ]),
    ]);

    function markChanged() {
      const current = clampInt(input.value, 0, 100);
      output.textContent = String(current);
      output.classList.remove("is-unset");
      row.classList.remove("is-unset");
      row.classList.add("is-set");
      input.setAttribute("aria-valuetext", String(current));
      if (typeof options.onChange === "function") options.onChange(key, current);
    }

    input.addEventListener("input", markChanged);
    input.addEventListener("change", markChanged);
    input.addEventListener("pointerdown", () => {
      window.setTimeout(markChanged, 0);
    });

    return { element: row, input, output };
  }

  /* ---------------------------------------------------------------------
   * Post-session Jian 12-item (1–7 Likert) + Open Comment
   * ------------------------------------------------------------------ */

  function renderPostScreen(options) {
    const opts = options || {};
    const t = L();
    app.screen = "post";
    clear(els.main);

    let post = opts.preserveState && app.postState ? app.postState : null;
    if (!post) {
      post = {
        values: new Map(),
        commentValue: "",
        debriefChecked: false,
        errorText: "",
        submit: null,
        check: null,
        progress: null,
        error: null,
        manipulation: null,
        debrief: null,
        saving: false,
        locked: false,
        requestId: null,
      };
      app.postState = post;
    }

    const grid = h("div", { class: "post-grid" });
    t.jianItems.forEach((statement, index) => {
      const selectedVal = post.values.get(index) || null;
      const itemEl = h("div", {
        class: `likert-item${selectedVal !== null ? " is-set" : ""}`,
        "data-jian-index": String(index),
      });

      const group = h("div", {
        class: "likert-group",
        role: "radiogroup",
        "aria-label": `${index + 1}. ${statement}`,
      });

      for (let score = 1; score <= 7; score += 1) {
        const isSel = selectedVal === score;
        const btn = h("button", {
          type: "button",
          class: `likert-btn${isSel ? " is-selected" : ""}`,
          role: "radio",
          "aria-checked": isSel ? "true" : "false",
          "data-jian-btn": `${index}:${score}`,
          text: String(score),
        });
        btn.addEventListener("click", () => {
          if (post.saving || post.locked || app.busy) return;
          post.values.set(index, score);
          itemEl.classList.add("is-set");
          group.querySelectorAll(".likert-btn").forEach((other, idx) => {
            const active = idx + 1 === score;
            other.classList.toggle("is-selected", active);
            other.setAttribute("aria-checked", active ? "true" : "false");
          });
          setPostError("");
          updatePostControls();
        });
        group.append(btn);
      }

      itemEl.append(
        h("span", { class: "likert-text", text: `${index + 1}. ${statement}` }),
        group
      );
      grid.append(itemEl);
    });

    const manipulation = h("input", {
      id: "manipulation",
      name: "manipulation",
      type: "text",
      class: "text-input",
      maxlength: "240",
      autocomplete: "off",
      placeholder: t.commentPlaceholder,
      value: post.commentValue,
    });
    post.manipulation = manipulation;

    const debrief = h("input", {
      id: "debrief-ack",
      name: "debrief_ack",
      type: "checkbox",
    });
    debrief.checked = !!post.debriefChecked;
    post.debrief = debrief;

    const errorEl = h("p", {
      id: "post-error",
      class: "form-error",
      role: "alert",
      text: post.errorText || "",
      hidden: !post.errorText,
    });
    post.error = errorEl;

    const progress = h("p", {
      id: "post-progress",
      class: "post-progress",
      "aria-live": "polite",
    });
    post.progress = progress;

    const checkBtn = h("button", {
      type: "button",
      id: "post-check",
      class: "btn-secondary btn-small",
      text: t.btnCheckStatus,
      hidden: true,
    });
    checkBtn.addEventListener("click", checkPostStatus);
    post.check = checkBtn;

    const submitBtn = h("button", {
      type: "submit",
      id: "post-submit",
      class: "btn-primary",
      text: t.btnSubmitPost,
    });
    post.submit = submitBtn;

    const form = h("form", { id: "post-form", class: "post-form", novalidate: "" }, [
      h("fieldset", { class: "form-section" }, [
        h("legend", { text: t.jianLegend }),
        h("div", { class: "likert-legend" }, [
          h("span", { text: t.jianScaleLow }),
          h("span", { text: t.jianScaleMid }),
          h("span", { text: t.jianScaleHigh }),
        ]),
        grid,
      ]),
      h("div", { class: "post-extra" }, [
        h("div", {}, [
          h("label", { for: "manipulation", class: "field-label", text: t.commentLabel }),
          manipulation,
        ]),
        h("label", { class: "debrief-row", for: "debrief-ack" }, [
          debrief,
          h("span", { text: t.debriefCheckLabel }),
        ]),
      ]),
      errorEl,
      h("div", { class: "post-foot" }, [
        progress,
        h("div", { class: "post-actions" }, [checkBtn, submitBtn]),
      ]),
    ]);

    form.addEventListener("submit", onPostSubmit);
    manipulation.addEventListener("input", () => {
      post.commentValue = manipulation.value;
      setPostError("");
      updatePostControls();
    });
    debrief.addEventListener("change", () => {
      post.debriefChecked = debrief.checked;
      setPostError("");
      updatePostControls();
    });

    const intro = h("div", { class: "post-intro" }, [
      h("p", { class: "eyebrow", text: t.postEyebrow }),
      h("h2", { id: "post-title", text: t.postTitle }),
      h("p", { text: t.postSub }),
    ]);

    els.main.append(h("section", {
      class: "post-screen",
      "aria-labelledby": "post-title",
    }, [intro, form]));

    updatePostControls();
    if (!opts.preserveState) focusMainSoon();
  }

  function updatePostControls() {
    const post = app.postState;
    if (!post) return;
    const t = L();
    const count = post.values.size;
    const textOk = post.commentValue.trim().length > 0;
    const debriefOk = !!post.debriefChecked;
    const missing = [];
    if (!textOk) missing.push(t.postMissingComment);
    if (!debriefOk) missing.push(t.postMissingDebrief);
    const complete = count === JIAN_COUNT && textOk && debriefOk;

    post.progress.textContent = complete
      ? t.postProgressDone
      : t.postProgressMissing(count, missing);

    const ready = complete && !post.saving && !post.locked && !app.busy;
    post.submit.disabled = !ready;
    post.submit.textContent = post.saving ? t.btnSubmittingPost : t.btnSubmitPost;

    document.querySelectorAll(".likert-btn").forEach((btn) => {
      btn.disabled = post.saving || post.locked;
    });
    post.manipulation.disabled = post.saving || post.locked;
    post.debrief.disabled = post.saving || post.locked;
    post.check.hidden = !(post.locked || !post.error.hidden);
    post.check.disabled = !!app.busy;
  }

  function setPostError(message) {
    const post = app.postState;
    if (!post || !post.error) return;
    post.errorText = message || "";
    post.error.textContent = post.errorText;
    post.error.hidden = !post.errorText;
  }

  async function onPostSubmit(event) {
    event.preventDefault();
    const post = app.postState;
    if (!post || post.saving || post.locked || app.busy) return;
    if (post.values.size !== JIAN_COUNT || !post.commentValue.trim() || !post.debriefChecked) {
      setPostError(L().errPostIncomplete);
      updatePostControls();
      return;
    }

    const jian = [];
    for (let i = 0; i < JIAN_COUNT; i += 1) {
      jian.push(clampInt(post.values.get(i), 1, 7));
    }
    const manipulation = post.commentValue.trim().slice(0, 240);
    if (!post.requestId) post.requestId = newRequestId("post");

    post.saving = true;
    setPostError("");
    updatePostControls();
    beginBusy("post");

    try {
      const raw = await api(
        API.post,
        () => ({
          participant: app.participant,
          request_id: post.requestId,
          jian,
          manipulation,
          debrief_ack: true,
          ui_lang: app.lang,
        }),
        { attempts: 1 }
      );
      const next = sanitizeStatus(raw);
      endBusy();
      post.saving = false;
      if (next.state === "complete" && next.post_done !== false) {
        app.status = next;
        showCompletionFromPost();
        return;
      }
      post.locked = true;
      setPostError(L().errPostUnconfirmed);
      updatePostControls();
      await checkPostStatus();
    } catch (err) {
      endBusy();
      post.saving = false;
      if (isDefinitive(err)) {
        post.requestId = null;
        setPostError(errorMessage(err));
        updatePostControls();
        return;
      }
      post.locked = true;
      setPostError(`${errorMessage(err)} ${L().errPostUnconfirmed}`);
      updatePostControls();
      await checkPostStatus();
    }
  }

  async function checkPostStatus() {
    const post = app.postState;
    if (!post || app.busy) return;
    beginBusy("reconcile");
    try {
      const raw = await fetchStatusRaw();
      const next = sanitizeStatus(raw);
      endBusy();
      if (next.post_done === true) {
        app.status = next;
        showCompletionFromPost();
        return;
      }
      if (next.state === "complete" && next.post_done === false) {
        post.locked = false;
        setPostError("");
        updatePostControls();
      } else if (next.state !== "complete") {
        app.postState = null;
        applyStatus(raw);
      }
    } catch (err) {
      endBusy();
      setPostError(errorMessage(err));
      updatePostControls();
    }
  }

  function showCompletionFromPost() {
    const base = app.status || {};
    app.status = { ...base, state: "complete", post_done: true };
    app.justPosted = true;
    app.screen = "complete";
    app.postState = null;
    stopTimerHandle();
    setPractice(false);
    clearAlert();
    closeModal({ restoreFocus: false });
    renderHeader();
    renderFooter();
    renderCompleteScreen();
  }

  /* ---------------------------------------------------------------------
   * Final Debrief / Complete Screen
   * ------------------------------------------------------------------ */

  function renderCompleteScreen() {
    const t = L();
    app.screen = "complete";
    app.postState = null;
    clear(els.main);

    const newBtn = h("button", {
      type: "button",
      class: "btn-primary",
      id: "new-participant-btn",
      text: t.btnNewParticipant,
    });
    newBtn.addEventListener("click", startNewParticipant);

    const card = h("section", {
      class: "center-card debrief-card",
      "aria-labelledby": "complete-title",
    }, [
      h("p", { class: "eyebrow", text: t.debriefEyebrow }),
      h("h2", { id: "complete-title", text: t.debriefTitle }),
      h("p", { text: t.debriefThanks(app.participant || "") }),
      h("div", { class: "debrief-box" }, [
        h("strong", { text: t.debriefBoxTitle }),
        h("span", { text: t.debriefBoxBody }),
      ]),
      h("p", { text: t.debriefCloseHint }),
      h("div", { class: "debrief-actions" }, [newBtn]),
    ]);

    els.main.append(card);
    focusMainSoon();
  }

  /* ---------------------------------------------------------------------
   * Session switching
   * ------------------------------------------------------------------ */

  function changeParticipant() {
    if (app.busy) return;
    if (!window.confirm(L().confirmChangeParticipant)) return;
    clearSavedParticipant();
    resetToGate();
  }

  function startNewParticipant() {
    if (app.busy) return;
    clearSavedParticipant();
    resetToGate();
  }

  function resetToGate() {
    clearAllInitialDecisions(app.participant);
    stopTimerHandle();
    closeModal({ restoreFocus: false });
    clearAlert();
    app.participant = null;
    app.status = null;
    app.screen = "gate";
    app.busy = null;
    app.postState = null;
    app.justPosted = false;
    app.decision = emptyDecision(null);
    app.lastRoundKey = null;
    app.locks = { round: false, rating: false, post: false };
    setPractice(false);
    renderGate({});
  }

  /* ---------------------------------------------------------------------
   * Startup
   * ------------------------------------------------------------------ */

  function init() {
    app.lang = detectInitialLang();
    applyDocumentLang();
    fitStage();
    window.addEventListener("resize", fitStage);
    window.addEventListener("orientationchange", fitStage);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) tickTimer();
    });
    window.addEventListener("unhandledrejection", () => {
      if (app.busy) return;
      if (app.screen === "round" && !app.modal) {
        showAlert(L().errGeneric, [
          { label: L().btnCheckStatus, onClick: refreshStatusManual },
        ], { blocking: true });
      }
    });

    const saved = loadSavedParticipant();
    if (saved) {
      app.participant = saved;
      renderLoading();
      loadStatusFor(saved);
    } else {
      renderGate({});
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
