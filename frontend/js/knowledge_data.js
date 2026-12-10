/**
 * StrumCraft Atelier · 吉他乐理与演奏学院（零基础到高手 · 4 阶段 12 课）
 * 融合教材体系：
 *  - 《吉他自学从入门到精通》（陈飞 著）：零基础记谱、节拍时值、音程、大小调音阶、顺阶与离调和弦、Slash/强力和弦、教会调式与色彩音阶
 *  - 《吉他高手进阶之路！吉他和弦完全攻略》（[日] 山口和也 著）：6弦~1弦根音配置体系、引伸音 Tension、省略根音 Rootless、开放空弦与 Top Note 实战
 */

export const KNOWLEDGE_STAGES = [
  {
    id: "stage-1",
    number: "卷一",
    title: "入门基础",
    subtitle: "从品格半音、看谱认弦到基本节拍与时值",
    color: "pine",
  },
  {
    id: "stage-2",
    number: "卷二",
    title: "音阶与和弦",
    subtitle: "自然大调、变调夹转调、音程距离与和弦构成",
    color: "bronze",
  },
  {
    id: "stage-3",
    number: "卷三",
    title: "弹唱与编配",
    subtitle: "顺阶和声功能、离调与斜杠低音、常用演奏技法",
    color: "amber",
  },
  {
    id: "stage-4",
    number: "卷四",
    title: "高把位与调式",
    subtitle: "全指板根音配置、引伸音与省略根音、开放空弦与调式音阶",
    color: "indigo",
  },
];

export const INTERVALS_LAB = [
  { id: "m2", name: "小二度", en: "m2", semitones: 1, degree: "♭2", feel: "极度紧张・半音摩擦（像警报或悬疑电影）", guitarOffset: "同弦 +1 品", demoNotes: [{ s: 3, f: 5 }, { s: 3, f: 6 }] },
  { id: "M2", name: "大二度", en: "M2", semitones: 2, degree: "2 / 9", feel: "清新明亮・像走路迈出自然一步（add9 色彩）", guitarOffset: "同弦 +2 品", demoNotes: [{ s: 3, f: 5 }, { s: 3, f: 7 }] },
  { id: "m3", name: "小三度", en: "m3", semitones: 3, degree: "♭3", feel: "温柔忧郁・决定「小和弦」伤感气质的关键", guitarOffset: "同弦 +3 品 / 高一弦 -2 品", demoNotes: [{ s: 3, f: 5 }, { s: 2, f: 4 }] },
  { id: "M3", name: "大三度", en: "M3", semitones: 4, degree: "3", feel: "阳光开朗・决定「大和弦」明亮气质的关键", guitarOffset: "高一弦 -1 品（3→2弦为同品）", demoNotes: [{ s: 3, f: 5 }, { s: 2, f: 5 }] },
  { id: "P4", name: "纯四度", en: "P4", semitones: 5, degree: "4 / 11", feel: "悬停未决・吉他绝大多数相邻琴弦的距离", guitarOffset: "高一弦同品（3→2弦 +1 品）", demoNotes: [{ s: 3, f: 5 }, { s: 2, f: 6 }] },
  { id: "TT", name: "增四 / 减五", en: "#4 / ♭5", semitones: 6, degree: "#11 / ♭5", feel: "三全音张力・属七和弦渴望解决的引擎", guitarOffset: "高一弦 +1 品（3→2弦 +2 品）", demoNotes: [{ s: 3, f: 5 }, { s: 2, f: 7 }] },
  { id: "P5", name: "纯五度", en: "P5", semitones: 7, degree: "5", feel: "空旷扎实・摇滚强力和弦的钢铁骨架", guitarOffset: "高一弦 +2 品（3→2弦 +3 品）", demoNotes: [{ s: 5, f: 3 }, { s: 4, f: 5 }] },
  { id: "m6", name: "小六度", en: "m6", semitones: 8, degree: "♭6 / ♭13", feel: "深情哀婉・华语抒情小调最催泪的音程", guitarOffset: "跨一弦 -2 品", demoNotes: [{ s: 5, f: 3 }, { s: 3, f: 1 }] },
  { id: "M6", name: "大六度", en: "M6", semitones: 9, degree: "6 / 13", feel: "温暖怀旧・爵士与 City Pop 的优雅甜味", guitarOffset: "跨一弦 -1 品", demoNotes: [{ s: 5, f: 3 }, { s: 3, f: 2 }] },
  { id: "m7", name: "小七度", en: "m7", semitones: 10, degree: "♭7", feel: "松弛律动・R&B 小七/属七和弦灵魂", guitarOffset: "跨一弦同品", demoNotes: [{ s: 5, f: 3 }, { s: 3, f: 3 }] },
  { id: "M7", name: "大七度", en: "M7", semitones: 11, degree: "7", feel: "梦幻通透・Neo-Soul / 夕阳海边氛围感", guitarOffset: "跨一弦 +1 品", demoNotes: [{ s: 5, f: 3 }, { s: 3, f: 4 }] },
  { id: "P8", name: "纯八度", en: "P8", semitones: 12, degree: "8", feel: "完全融合・同音名高八度（指板坐标锚点）", guitarOffset: "6/5弦跨一弦 +2 品；4/3弦 +3 品", demoNotes: [{ s: 5, f: 3 }, { s: 3, f: 5 }] },
];

export const NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
export const NOTE_NAMES_FLAT  = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];

export const DIATONIC_KEYS = [
  { key: "C",  label: "C 大调（零升降・新手第一调）", rootPc: 0,  useFlats: false, capoTip: "开放把位直接弹（Capo 0）" },
  { key: "G",  label: "G 大调（1升号 F#・民谣最顺手）", rootPc: 7,  useFlats: false, capoTip: "开放把位几乎零横按，最适合木吉他弹唱" },
  { key: "D",  label: "D 大调（2升号・明亮清脆）", rootPc: 2,  useFlats: false, capoTip: "原调很顺手，或 Capo 2 用 C 调指法" },
  { key: "A",  label: "A 大调（3升号・流行/摇滚）", rootPc: 9,  useFlats: false, capoTip: "原调或 Capo 2 用 G 调指法" },
  { key: "E",  label: "E 大调（4升号・蓝调/开放空弦）", rootPc: 4,  useFlats: false, capoTip: "善用 6/1 弦 E 空弦共鸣" },
  { key: "F",  label: "F 大调（1降号 Bb・流行抒情）", rootPc: 5,  useFlats: true,  capoTip: "建议 Capo 5 用 C 调，或 Capo 3 用 D 调" },
  { key: "Bb", label: "Bb 大调（2降号・华语流行高频）", rootPc: 10, useFlats: true,  capoTip: "经典 Capo 3 用 G 调指法" },
  { key: "Eb", label: "Eb 大调（3降号・R&B/灵魂乐）", rootPc: 3,  useFlats: true,  capoTip: "建议 Capo 3 用 C 调，或 Capo 1 用 D 调" },
  { key: "Ab", label: "Ab 大调（4降号・灵魂乐与 R&B 常用）", rootPc: 8, useFlats: true, capoTip: "常用 Capo 1 配合 G 调指法（Am7 → D → Gmaj7 → Em7）" },
];

export const DIATONIC_DEGREES = [
  { degree: 1, romanTriad: "I",    roman7: "Imaj7",  semi: 0,  qTriad: "",    q7: "maj7", func: "主功能 (T)",   desc: "家与起点，最稳重" },
  { degree: 2, romanTriad: "ii",   roman7: "ii7",    semi: 2,  qTriad: "m",   q7: "m7",   func: "下属 (SD)",   desc: "柔和过渡，R&B 2-5-1 起点" },
  { degree: 3, romanTriad: "iii",  roman7: "iii7",   semi: 4,  qTriad: "m",   q7: "m7",   func: "主代理 (T)",  desc: "细腻忧郁，常连 vi / IV" },
  { degree: 4, romanTriad: "IV",   roman7: "IVmaj7", semi: 5,  qTriad: "",    q7: "maj7", func: "下属 (SD)",   desc: "开阔推进，副歌抬升" },
  { degree: 5, romanTriad: "V",    roman7: "V7",     semi: 7,  qTriad: "",    q7: "7",    func: "属功能 (D)",  desc: "最强张力，渴望回家" },
  { degree: 6, romanTriad: "vi",   roman7: "vi7",    semi: 9,  qTriad: "m",   q7: "m7",   func: "关系小调 (T)", desc: "抒情伤感核心" },
  { degree: 7, romanTriad: "vii°", roman7: "viiø7",  semi: 11, qTriad: "dim", q7: "m7b5", func: "属代理 (D)",  desc: "半减七，常接 III7 去 vi" },
];

export const CLASSIC_PROGRESSIONS = [
  { name: "1–6–4–5（流行抒情基础循环）", degrees: [1, 6, 4, 5], use7: false, note: "《晴天》《爱很简单》等流行抒情曲常用的基础进行" },
  { name: "2–5–1–6（R&B 与 Neo-Soul 常用）", degrees: [2, 5, 1, 6], use7: true, note: "经典爵士与灵魂乐进行：ii7 → V → Imaj7 → vi7" },
  { name: "4–5–3–6（抒情下属推进）", degrees: [4, 5, 3, 6], use7: true, note: "华语与日系流行常用进行，改用 maj7 与 m7 后声部更柔和" },
  { name: "1–5–6–4（常见欧美四和弦）", degrees: [1, 5, 6, 4], use7: false, note: "现代流行高频使用的稳定四小节循环" },
];

export const SCALES_LAB = [
  {
    id: "major",
    name: "自然大调音阶 (Ionian)",
    chapter: "陈飞 第5章 / 第12章",
    formula: "1  2  3  4  5  6  7",
    intervals: [0, 2, 4, 5, 7, 9, 11],
    mood: "明亮・阳光・流行主旋律基础",
    chords: "适配 Imaj7 / IVmaj7 / 大三和弦",
    tip: "规律是「全-全-半-全-全-全-半」。熟悉一个把位后，整体平移就能弹出 12 个调。",
  },
  {
    id: "minor",
    name: "自然小调音阶 (Aeolian)",
    chapter: "陈飞 第5章 / 第12章",
    formula: "1  2  ♭3  4  5  ♭6  ♭7",
    intervals: [0, 2, 3, 5, 7, 8, 10],
    mood: "深沉・抒情・摇滚与民谣小调",
    chords: "适配 vi7 / iim7 / 小三和弦",
    tip: "A 自然小调与 C 自然大调组成音一模一样，只是主音停在 6 (La)。",
  },
  {
    id: "maj_pent",
    name: "大调五声音阶",
    chapter: "陈飞 第16章",
    formula: "1  2  3  5  6",
    intervals: [0, 2, 4, 7, 9],
    mood: "通透、开阔、民谣与国风常用",
    chords: "适配大调多数顺阶和弦",
    tip: "去掉容易与和弦冲突的 4 音与 7 音，在弹唱间隙加花不易出错。",
  },
  {
    id: "min_pent",
    name: "小调五声音阶",
    chapter: "陈飞 第16章",
    formula: "1  ♭3  4  5  ♭7",
    intervals: [0, 3, 5, 7, 10],
    mood: "律动・蓝调・R&B / 摇滚 Solo 必备",
    chords: "适配小调进行、属七蓝调与 Neo-Soul",
    tip: "吉他手第一条即兴音阶！每根弦只需按 2 个音，手指极容易记住。",
  },
  {
    id: "blues",
    name: "蓝调音阶 (Blues Scale)",
    chapter: "陈飞 第17章",
    formula: "1  ♭3  4  ♭5  5  ♭7",
    intervals: [0, 3, 5, 6, 7, 10],
    mood: "布鲁斯、摇滚与 R&B 常用",
    chords: "适配 7 / m7 蓝调与 Neo-Soul 装饰音",
    tip: "在小调五声中加入 ♭5 蓝调音（青绿色标点），搭配滑音或推弦很自然。",
    highlightIntervals: [6],
  },
  {
    id: "dorian",
    name: "多利亚调式 (Dorian)",
    chapter: "陈飞 第12章",
    formula: "1  2  ♭3  4  5  6  ♭7",
    intervals: [0, 2, 3, 5, 7, 9, 10],
    mood: "微醺・都会・Funk / Neo-Soul / Jazz",
    chords: "适配 ii7（如 Am7 / Dm7）与小调 Funk",
    tip: "比自然小调多一个明亮的「大六度 6 音」，消除了悲情，变得时髦松弛。",
    highlightIntervals: [9],
  },
  {
    id: "lydian",
    name: "利底亚调式 (Lydian)",
    chapter: "陈飞 第12章",
    formula: "1  2  3  #4  5  6  7",
    intervals: [0, 2, 4, 6, 7, 9, 11],
    mood: "开阔、漂浮、电影配乐与 City Pop",
    chords: "适配 IVmaj7 / maj7(#11)",
    tip: "把自然大调的 4 音升高半音为 #4，会产生明亮而微带悬浮感的色彩。",
    highlightIntervals: [6],
  },
  {
    id: "mixolydian",
    name: "混合利底亚调式 (Mixolydian)",
    chapter: "陈飞 第12章",
    formula: "1  2  3  4  5  6  ♭7",
    intervals: [0, 2, 4, 5, 7, 9, 10],
    mood: "洒脱・复古・经典摇滚与 Funk",
    chords: "适配 V7 属七和弦（如 G7 / D7）",
    tip: "自然大调降 7 音成 ♭7，完美贴合属七和弦的 1–3–5–♭7 骨架。",
    highlightIntervals: [10],
  },
  {
    id: "harmonic_minor",
    name: "和声小调音阶",
    chapter: "陈飞 第13章",
    formula: "1  2  ♭3  4  5  ♭6  7",
    intervals: [0, 2, 3, 5, 7, 8, 11],
    mood: "古典・戏剧张力・拉丁与新古典",
    chords: "解释了小调里为什么总会出现大属七 V7（如 Am 调里的 E7）",
    tip: "把自然小调 ♭7 升半音成导音 7，产生强烈的回归拉力。",
    highlightIntervals: [11],
  },
];

/**
 * 12 篇严格循序渐进的图文交互课程
 */
export const KNOWLEDGE_LESSONS = [
  // ================= STAGE 01: 零基础启蒙 =================
  {
    id: "sound-semitone-fretboard",
    num: "01",
    stageId: "stage-1",
    book: "chenfei",
    bookLabel: "陈飞 第2章",
    readTime: "3 分钟",
    icon: "🎹",
    title: "半音、全音与指板音位",
    tagline: "吉他相邻两品相差一个半音，先弄清十二个音在琴颈上的排列规律。",
    tags: ["入门", "半音与全音", "音名", "品格"],
    sections: [
      {
        heading: "一、十二平均律与品格距离",
        paragraphs: [
          "无论是民谣弹唱还是 R&B 编曲，一个八度内共分为 **12 个等距的半音**，超出这 12 个音便进入高八度或低八度的同名循环。",
          "在吉他指板上，**向右移动 1 品升高 1 个半音，移动 2 品升高 1 个全音**。钢琴把 12 个音分成白键和黑键，吉他则把它们按顺序排成一条直线。",
        ],
        callout: {
          title: "记忆要点：两处天然半音",
          text: "七个自然音 `C – D – E – F – G – A – B` 中，只有 **E 与 F**、**B 与 C** 之间只隔 **1 品（半音，无黑键）**；其余相邻自然音均隔 **2 品（全音）**。",
        },
        diagram: "chromatic_piano_fretboard",
      },
      {
        heading: "二、等音关系：为什么 C# 与 Db 在同一品",
        paragraphs: [
          "对照上图可以看到：C 往高走 1 品记作 **C#（升 C）**，D 往低退 1 品记作 **Db（降 D）**，在吉他上按的是**同一品格**（称为等音）。",
          "实际记谱中，G、D、A 调习惯使用升号（如 `F#`、`C#`）；F、Bb、Ab 调习惯使用降号（如 `Bb`、`Db`、`Ab`）。",
        ],
      },
    ],
  },

  {
    id: "tuning-and-fretboard",
    num: "02",
    stageId: "stage-1",
    book: "chenfei",
    bookLabel: "陈飞 第1–2章",
    readTime: "4 分钟",
    icon: "🎸",
    title: "标准调音、和弦图与六线谱",
    tagline: "先认清六根弦的顺序，再把和弦图和六线谱上的符号一一对应起来。",
    tags: ["和弦图", "六线谱", "调音", "指法编号"],
    sections: [
      {
        heading: "一、六根弦的顺序与标准定音",
        paragraphs: [
          "抱好吉他低头看时，离眼睛最近、最粗的是 **6 弦（低音 E）**，离地面最近、最细的是 **1 弦（高音 e）**。从粗到细的标准定音依次为 **E – A – D – G – B – e**。",
          "点击下方六个弦钮，先听辨各根空弦的标准音高：",
        ],
        interactiveType: "tuner",
      },
      {
        heading: "二、和弦图与六线谱的对应读法",
        paragraphs: [
          "初学者最容易把和弦图和六线谱的方向搞混：**和弦图**相当于把吉他竖起来正对自己（左为 6 弦、右为 1 弦）；**六线谱**相当于低头看怀里的琴颈（上为 1 弦、下为 6 弦）。",
        ],
        diagram: "chord_tab_anatomy",
        callout: {
          title: "工作台中的 × 传统谱与数字谱",
          text: "弹唱谱里，左手先按住小节上方的和弦图，六线谱中的 **×** 表示右手拨响对应琴弦；按快捷键 **P** 可切换为 **数字模式**，直接显示每根弦所按品位（`0` 为空弦）。",
        },
      },
      {
        heading: "三、5 品实音调音法",
        paragraphs: [
          "标准定音下相邻两弦大多相隔 5 个半音，只有 3 弦到 2 弦相隔 4 个半音。因此：**6 弦 5 品 = 5 弦空弦 (A)**、5 弦 5 品 = 4 弦空弦 (D)、4 弦 5 品 = 3 弦空弦 (G)、**3 弦 4 品 = 2 弦空弦 (B)**、2 弦 5 品 = 1 弦空弦 (e)。",
        ],
      },
    ],
  },

  {
    id: "reading-tab-and-rhythm",
    num: "03",
    stageId: "stage-1",
    book: "chenfei",
    bookLabel: "陈飞 第2–3章",
    readTime: "4 分钟",
    icon: "⏱️",
    title: "拍号、小节与音符时值",
    tagline: "和弦按对之后，能否弹稳一首歌，关键在于小节拍点与切分时值。",
    tags: ["节奏", "4/4拍", "八分音符", "十六分音符"],
    sections: [
      {
        heading: "一、4/4 拍与音符时值划分",
        paragraphs: [
          "大多数流行与 R&B 歌曲采用 **4/4 拍**（以四分音符为一拍，每小节四拍），随节拍默数 `1 – 2 – 3 – 4` 即为一个完整小节。",
          "下图展示了 1 个小节按倍速细分出的各级时值，点击任意一行可以直接听对应的木吉他节拍密度：",
        ],
        diagram: "rhythm_pyramid",
      },
      {
        heading: "二、右手匀速摆动与切分扫弦",
        paragraphs: [
          "扫弦容易忽快忽慢，往往是因为遇到空拍时右手停在半空。更稳定的练法是让右手像钟摆一样保持匀速：八分音符律动中，**正拍（1、2、3、4）向下，反拍（&）向上**，遇到延音或休止时手照常空挥但不碰弦。",
        ],
        demoSnippets: [
          {
            title: "4/4 经典民谣八分分解（5-3-2-3-1-3-2-3）",
            desc: "每拍平均弹 2 个八分音符：大拇指管 6/5/4 弦低音，食/中/无名指分别管 3/2/1 弦。",
            bpm: 84,
            events: [
              { beat: 0, type: "pluck", notes: [{ string: 6, fret: 3 }] },
              { beat: 0.5, type: "pluck", notes: [{ string: 3, fret: 0 }] },
              { beat: 1.0, type: "pluck", notes: [{ string: 2, fret: 0 }] },
              { beat: 1.5, type: "pluck", notes: [{ string: 3, fret: 0 }] },
              { beat: 2.0, type: "pluck", notes: [{ string: 1, fret: 3 }] },
              { beat: 2.5, type: "pluck", notes: [{ string: 3, fret: 0 }] },
              { beat: 3.0, type: "pluck", notes: [{ string: 2, fret: 0 }] },
              { beat: 3.5, type: "pluck", notes: [{ string: 3, fret: 0 }] },
            ],
          },
          {
            title: "流行弹唱万能切分扫弦（↓  ↓↑  ↑↓↑）",
            desc: "第 3 拍正拍空挥延音，靠第 2 拍反拍和第 3 拍反拍制造摇摆律动感。",
            bpm: 92,
            events: [
              { beat: 0, type: "strum_down", notes: [{ string: 6, fret: 3 }, { string: 5, fret: 2 }, { string: 4, fret: 0 }, { string: 3, fret: 0 }, { string: 2, fret: 0 }, { string: 1, fret: 3 }] },
              { beat: 1.0, type: "strum_down", notes: [{ string: 6, fret: 3 }, { string: 5, fret: 2 }, { string: 4, fret: 0 }, { string: 3, fret: 0 }, { string: 2, fret: 0 }, { string: 1, fret: 3 }] },
              { beat: 1.5, type: "strum_up", notes: [{ string: 4, fret: 0 }, { string: 3, fret: 0 }, { string: 2, fret: 0 }, { string: 1, fret: 3 }] },
              { beat: 2.5, type: "strum_up", notes: [{ string: 4, fret: 0 }, { string: 3, fret: 0 }, { string: 2, fret: 0 }, { string: 1, fret: 3 }] },
              { beat: 3.0, type: "strum_down", notes: [{ string: 6, fret: 3 }, { string: 5, fret: 2 }, { string: 4, fret: 0 }, { string: 3, fret: 0 }, { string: 2, fret: 0 }, { string: 1, fret: 3 }] },
              { beat: 3.5, type: "strum_up", notes: [{ string: 4, fret: 0 }, { string: 3, fret: 0 }, { string: 2, fret: 0 }, { string: 1, fret: 3 }] },
            ],
          },
        ],
      },
    ],
  },

  // ================= STAGE 02: 核心乐理基石 =================
  {
    id: "scale-and-capo",
    num: "04",
    stageId: "stage-2",
    book: "chenfei",
    bookLabel: "陈飞 第2、5章",
    readTime: "4 分钟",
    icon: "🪜",
    title: "自然大调音阶与变调夹换调",
    tagline: "用全全半全全全半推出十二个大调，理解变调夹转调的实际原理。",
    tags: ["音阶", "全全半全全全半", "首调", "变调夹"],
    sections: [
      {
        heading: "一、自然大调的音程结构",
        paragraphs: [
          "从 12 个半音中按 **全 – 全 – 半 – 全 – 全 – 全 – 半** 的间距（对应指板品位跳动 `+2, +2, +1, +2, +2, +2, +1`）选出 7 个音，便构成 **自然大调音阶**（唱名 `1 2 3 4 5 6 7`）。",
        ],
        diagram: "major_scale_staircase",
      },
      {
        heading: "二、首调唱名与变调夹转调",
        paragraphs: [
          "简谱采用**首调唱名法**：无论曲目是什么调，主音一律唱作 `1 (Do)`。在 C 大调里 `C = 1`，在 G 大调里 `G = 1`，在 Ab 大调里 `Ab = 1`。",
          "**变调夹（Capo）**相当于一根可移动的琴枕：每往高品夹一品，六根空弦整体升高 1 个半音。因此原调为 **Ab 大调**（4 个降号）的歌曲，夹上 **Capo 1** 后，左手改用开放把位的 **G 调指法**（`Am7 → D → Gmaj7 → Em7`），实际音响依然与原曲 Ab 调完全一致。",
        ],
        callout: {
          title: "关系大小调对照",
          text: "每个大调都有一个共用相同 7 个音的关系自然小调，其主音位于大调主音**下方 3 个半音（第 6 级）**：例如 C 大调 ↔ A 小调、G 大调 ↔ E 小调、Ab 大调 ↔ F 小调。",
        },
      },
    ],
  },

  {
    id: "interval-lab",
    num: "05",
    stageId: "stage-2",
    book: "chenfei",
    bookLabel: "陈飞 第4章",
    readTime: "5 分钟",
    icon: "📐",
    title: "音程关系与指板位置",
    tagline: "和弦与音阶都由音程组合而成，先听辨音程色彩，再记清指板上的相对位置。",
    tags: ["音程", "三度", "五度", "七度", "指板几何"],
    sections: [
      {
        heading: "一、音程的听感与指板几何",
        paragraphs: [
          "音程指的是**两个音之间相隔的半音数**。比如从 C 到 E 相差 4 个半音，称为大三度，听感明亮稳定；从 C 到 Eb 相差 3 个半音，称为小三度，听感柔和偏暗。",
          "点击下方 12 张音程卡片，可以先听分解单音、再听双音和声，并留意每种音程在吉他琴弦间的相对位置：",
        ],
        interactiveType: "intervals",
        callout: {
          title: "2 弦偏移补偿规则",
          text: "吉他相邻琴弦大多相差 5 个半音，只有 **3 弦到 2 弦相差 4 个半音**。因此，只要指型跨越了 3 弦与 2 弦，落在 2 弦和 1 弦上的按位都要整体向高品方向移动 **+1 品**。",
        },
      },
    ],
  },

  {
    id: "triads-and-sevenths",
    num: "06",
    stageId: "stage-2",
    book: "yamaguchi",
    bookLabel: "陈飞 第6章 × 山口和也 第1章",
    readTime: "6 分钟",
    icon: "🧱",
    title: "三和弦、七和弦与六和弦构成",
    tagline: "按三度叠置推导十四种常见吉他和弦的组成音，对照听辨各自色彩。",
    tags: ["三和弦", "七和弦", "maj7", "m7", "sus4", "六和弦"],
    sections: [
      {
        heading: "一、三度叠置原理",
        paragraphs: [
          "从音阶中每隔一个音向上叠加（`1 + 3 + 5`），构成最基础的**三和弦**；继续向上叠加七音（`1 + 3 + 5 + 7`），则形成色彩更细腻的**七和弦**。",
          "点击下方构成图中的任意一组，可以直接对比改动一个半音后和弦听感的变化：",
        ],
        diagram: "chord_stacking_blocks",
      },
      {
        heading: "二、五种常用三和弦对比",
        paragraphs: [
          "**3 音决定大小调属性**（大三度明亮，小三度偏暗）；以 4 音暂代 3 音为 **sus4（挂四）**；5 音升高半音为 **aug（增三）**，降低半音为 **dim（减三）**。",
        ],
        chords: [
          { symbol: "C", formula: "1 - 3 - 5", notes: "C E G", desc: "明亮开朗・大三和弦", voicing: { frets: [-1, 3, 2, 0, 1, 0], fingers: [0, 3, 2, 0, 1, 0], base_fret: 1 } },
          { symbol: "Cm", formula: "1 - ♭3 - 5", notes: "C Eb G", desc: "柔和忧郁・小三和弦", voicing: { frets: [-1, 3, 5, 5, 4, 3], fingers: [0, 1, 3, 4, 2, 1], base_fret: 3, barre: { fret: 3, from_string: 5, to_string: 1 }, is_barre: true } },
          { symbol: "Csus4", formula: "1 - 4 - 5", notes: "C F G", desc: "悬停推进・常解决回 C", voicing: { frets: [-1, 3, 3, 0, 1, 1], fingers: [0, 3, 4, 0, 1, 1], base_fret: 1 } },
          { symbol: "Caug", formula: "1 - 3 - #5", notes: "C E G#", desc: "半音爬升张力・增三", voicing: { frets: [-1, 3, 2, 1, 1, -1], fingers: [0, 4, 3, 1, 2, 0], base_fret: 1 } },
          { symbol: "Cdim", formula: "1 - ♭3 - ♭5", notes: "C Eb Gb", desc: "悬疑过渡・减三", voicing: { frets: [-1, 3, 4, 5, 4, -1], fingers: [0, 1, 2, 4, 3, 0], base_fret: 3 } },
        ],
      },
      {
        heading: "三、常用七和弦与六和弦",
        paragraphs: [
          "在 R&B、City Pop 与爵士吉他伴奏中，将基础三和弦替换为 **maj7（大七）**、**m7（小七）** 或六和弦，能明显柔化和声质感。点击下方和弦图逐一试听：",
        ],
        chords: [
          { symbol: "Cmaj7", formula: "1 - 3 - 5 - 7", notes: "C E G B", desc: "梦幻都会・Neo-Soul 主角", voicing: { frets: [-1, 3, 2, 0, 0, 0], fingers: [0, 3, 2, 0, 0, 0], base_fret: 1 } },
          { symbol: "C7", formula: "1 - 3 - 5 - ♭7", notes: "C E G Bb", desc: "三全音张力・布鲁斯/属七", voicing: { frets: [-1, 3, 2, 3, 1, 0], fingers: [0, 3, 2, 4, 1, 0], base_fret: 1 } },
          { symbol: "Cm7", formula: "1 - ♭3 - 5 - ♭7", notes: "C Eb G Bb", desc: "温润丝滑・最百搭的小七", voicing: { frets: [-1, 3, 5, 3, 4, 3], fingers: [0, 1, 3, 1, 2, 1], base_fret: 3, barre: { fret: 3, from_string: 5, to_string: 1 }, is_barre: true } },
          { symbol: "G7sus4", formula: "1 - 4 - 5 - ♭7", notes: "G C D F", desc: "R&B 标志性柔和属挂四", voicing: { frets: [3, -1, 3, 5, 3, -1], fingers: [1, 0, 2, 4, 3, 0], base_fret: 3 } },
          { symbol: "CmM7", formula: "1 - ♭3 - 5 - 7", notes: "C Eb G B", desc: "电影悬疑・小大七经过", voicing: { frets: [-1, 3, 5, 4, 4, 3], fingers: [0, 1, 4, 2, 3, 1], base_fret: 3, barre: { fret: 3, from_string: 5, to_string: 1 }, is_barre: true } },
          { symbol: "Bm7♭5", formula: "1 - ♭3 - ♭5 - ♭7", notes: "B D F A", desc: "小调 ii 级核心・半减七", voicing: { frets: [-1, 2, 3, 2, 3, -1], fingers: [0, 1, 3, 2, 4, 0], base_fret: 1 } },
          { symbol: "C#dim7", formula: "1 - ♭3 - ♭5 - ♭♭7", notes: "C# E G Bb", desc: "对称万能半音过渡和弦", voicing: { frets: [-1, 4, 5, 3, 5, -1], fingers: [0, 2, 3, 1, 4, 0], base_fret: 3 } },
          { symbol: "C6", formula: "1 - 3 - 5 - 6", notes: "C E G A", desc: "温暖复古・大六和弦", voicing: { frets: [-1, 3, 2, 2, 1, 0], fingers: [0, 4, 2, 3, 1, 0], base_fret: 1 } },
          { symbol: "Cm6", formula: "1 - ♭3 - 5 - 6", notes: "C Eb G A", desc: "微醺怀旧・小六和弦", voicing: { frets: [-1, 3, 1, 2, 1, -1], fingers: [0, 4, 1, 3, 2, 0], base_fret: 1 } },
        ],
      },
    ],
  },

  // ================= STAGE 03: 流行弹唱与编配思维 =================
  {
    id: "diatonic-lab",
    num: "07",
    stageId: "stage-3",
    book: "chenfei",
    bookLabel: "陈飞 第8章",
    readTime: "5 分钟",
    icon: "🧭",
    title: "顺阶和弦与和声功能",
    tagline: "认识大调七个顺阶和弦的级数编号，理解主、下属、属的功能流向。",
    tags: ["顺阶和弦", "级数", "和声功能", "1-6-4-5", "2-5-1"],
    sections: [
      {
        heading: "一、七个顺阶和弦与功能循环",
        paragraphs: [
          "以自然大调音阶的 7 个音分别为根音，仅使用调内音按三度叠置，便得到该调的 7 个顺阶和弦。所有大调的顺阶性质均一致：**1 大、2 小、3 小、4 大、5 大、6 小、7 减**（七和弦为 `Imaj7 – ii7 – iii7 – IVmaj7 – V7 – vi7 – viiø7`）。",
          "按和声功能可分为三组：**主功能 T（稳定）→ 下属功能 SD（展开）→ 属功能 D（张力并倾向回到主）**：",
        ],
        diagram: "harmony_function_cycle",
      },
      {
        heading: "二、十二调顺阶和弦与常见进行试听",
        paragraphs: [
          "在下方选择任意调性，可以单独试听各级和弦，或切换三和弦与七和弦连播常见进行：",
        ],
        interactiveType: "diatonic",
      },
    ],
  },

  {
    id: "non-diatonic-and-slash",
    num: "08",
    stageId: "stage-3",
    book: "chenfei",
    bookLabel: "陈飞 第8–10章",
    readTime: "5 分钟",
    icon: "✨",
    title: "离调和弦与斜杠低音进行",
    tagline: "次属七、四级小和弦与斜杠低音（Slash Chord）在流行编曲中的常见用法。",
    tags: ["离调和弦", "次属七", "IVm", "Slash和弦", "强力和弦"],
    sections: [
      {
        heading: "一、常见的调外借用和弦",
        paragraphs: [
          "在顺阶和弦之外，流行与 R&B 编曲常借用以下三类离调和弦来丰富色彩：",
          "• **次属七和弦（II7 / III7 / VI7）**：将小三和弦临时改为属七和弦（如 `Am → A7`、`Em → E7`、`Dm → D7`），增强向下五度目标和弦的牵引力（如 `B7 → Em7`）。",
          "• **四级小和弦（IVm）**：常见于 `IV → IVm → I`（如 `C → Cm → G`），仅将四级和弦的三音降半音，带来柔和的下行半音解决。",
          "• **降七级（♭VII）**：如 G 调中的 `F` 或 C 调中的 `Bb`，常见于摇滚、民谣与 R&B 段落。",
        ],
        chords: [
          { symbol: "E7 (C调 III7)", formula: "次属 → 拉向 Am", notes: "E G# B D", desc: "G# 导音强力牵引到 Am", voicing: { frets: [0, 2, 0, 1, 0, 0], fingers: [0, 2, 0, 1, 0, 0], base_fret: 1 } },
          { symbol: "D7 (C调 II7)", formula: "次属 → 拉向 G7", notes: "D F# A C", desc: "R&B / 爵士高频二级属七", voicing: { frets: [-1, -1, 0, 2, 1, 2], fingers: [0, 0, 0, 2, 1, 3], base_fret: 1 } },
          { symbol: "Fm (C调 IVm)", formula: "借用小下属 → 回 C", notes: "F Ab C", desc: "A → Ab → G 催泪半音下行", voicing: { frets: [1, 3, 3, 1, 1, 1], fingers: [1, 3, 4, 1, 1, 1], base_fret: 1, barre: { fret: 1, from_string: 6, to_string: 1 }, is_barre: true } },
          { symbol: "Bb (C调 ♭VII)", formula: "借用降七级 → 回 C", notes: "Bb D F", desc: "史诗/摇滚感进行", voicing: { frets: [-1, 1, 3, 3, 3, 1], fingers: [0, 1, 2, 3, 4, 1], base_fret: 1, barre: { fret: 1, from_string: 5, to_string: 1 }, is_barre: true } },
        ],
      },
      {
        heading: "二、斜杠低音（Slash Chord）与强力和弦",
        paragraphs: [
          "记号 **D/F#** 中，斜杠左侧表示上方和弦（D），右侧表示最低音（F#）。常见用法有三类：",
          "① **顺滑低音线条**：`G → D/F# → Em → C` 让最低音沿 `G → F# → E` 逐级下行，比直接大跳更连贯。",
          "② **挂留属和弦替代**：`F/G`（上方 F 三和弦配低音 G）在听感上等价于柔和的 `G9sus4`。",
          "③ **强力和弦（5 和弦）**：只保留根音与纯五度、省略三音，在扫弦和摇滚节奏中干脆利落。",
        ],
        chords: [
          { symbol: "D/F#", formula: "D 第一转位 (3音在底)", notes: "F# D A F#", desc: "G → D/F# → Em 黄金低音阶梯", voicing: { frets: [2, 0, 0, 2, 3, 2], fingers: [1, 0, 0, 2, 4, 3], base_fret: 1 } },
          { symbol: "C/B", formula: "低音经过 → 接 Am7", notes: "B E G C", desc: "C → C/B → Am7 民谣经典下行", voicing: { frets: [-1, 2, 2, 0, 1, 0], fingers: [0, 2, 3, 0, 1, 0], base_fret: 1 } },
          { symbol: "F/G", formula: "= G9sus4（流行神和弦）", notes: "G F A C", desc: "解决到 Cmaj7 梦幻通透", voicing: { frets: [3, -1, 3, 2, 1, 1], fingers: [3, 0, 4, 2, 1, 1], base_fret: 1 } },
          { symbol: "G5 (强力)", formula: "1 - 5 - 8（无3音）", notes: "G D G", desc: "配合右手制音 PM 推进节奏", voicing: { frets: [3, 5, 5, -1, -1, -1], fingers: [1, 3, 4, 0, 0, 0], base_fret: 3 } },
        ],
      },
    ],
  },

  {
    id: "left-right-techniques",
    num: "09",
    stageId: "stage-3",
    book: "chenfei",
    bookLabel: "陈飞 第3、9章",
    readTime: "4 分钟",
    icon: "🥁",
    title: "击弦、勾弦、滑音与拇指拍弦",
    tagline: "左手圆滑音（H / P / S）与右手拍弦（Slap）、掌根制音的常见写法与练法。",
    tags: ["击弦", "勾弦", "滑音", "拍弦Slap", "制音PM"],
    sections: [
      {
        heading: "一、左手圆滑音：击弦、勾弦与滑音",
        paragraphs: [
          "• **击弦 Hammer-On (H)**：右手拨响第一个低音后，左手另一指垂直锤击同弦更高品位带出第二个音。",
          "• **勾弦 Pull-Off (P)**：高品手指轻向下勾离琴弦，顺势带出下方已按好的低品音。",
          "• **滑音 Slide (S)**：按住琴弦沿品丝滑向目标品位，使两音平滑衔接。",
        ],
      },
      {
        heading: "二、右手拇指拍弦（Slap）与掌根制音（PM）",
        paragraphs: [
          "在缺少鼓组的纯吉他 R&B 伴奏里，演奏者常在第 2 拍和第 4 拍用**右手大拇指侧面轻拍低音弦撞击品丝**，既干脆截断延音，又补出反拍打击感。",
          "点击下方三段短练习，直接对比三种技法的声响特点：",
        ],
        demoSnippets: [
          {
            title: "R&B 拇指拍弦律动（抓弦 → 拍✕ → 勾弦 → 拍✕）",
            desc: "常见 R&B 右手律动：1、3 拍抓响和弦，2、4 拍拇指干脆拍弦制音。",
            bpm: 81,
            events: [
              { beat: 0, type: "pluck", notes: [{ string: 6, fret: 3 }, { string: 4, fret: 0 }, { string: 3, fret: 0 }, { string: 2, fret: 0 }] },
              { beat: 1.0, type: "mute", technique: "slap", notes: [{ string: 6, fret: 3 }] },
              { beat: 1.5, type: "pluck", notes: [{ string: 3, fret: 0 }, { string: 2, fret: 0 }] },
              { beat: 2.0, type: "pluck", notes: [{ string: 6, fret: 3 }, { string: 2, fret: 0 }] },
              { beat: 2.5, type: "pluck", notes: [{ string: 3, fret: 0 }] },
              { beat: 3.0, type: "mute", technique: "slap", notes: [{ string: 6, fret: 3 }] },
              { beat: 3.5, type: "pluck", notes: [{ string: 4, fret: 0 }, { string: 3, fret: 0 }] },
            ],
          },
          {
            title: "击弦 + 勾弦加花（G 大调前奏经典味）",
            desc: "4弦 0→2 击弦接 3弦 0→2 击勾回落，流行弹唱最常用的连接乐句。",
            bpm: 92,
            events: [
              { beat: 0, type: "pluck", notes: [{ string: 6, fret: 3 }, { string: 4, fret: 0 }] },
              { beat: 0.5, type: "pluck", notes: [{ string: 4, fret: 2 }] },
              { beat: 1.0, type: "pluck", notes: [{ string: 3, fret: 0 }] },
              { beat: 1.5, type: "pluck", notes: [{ string: 3, fret: 2 }] },
              { beat: 2.0, type: "pluck", notes: [{ string: 3, fret: 0 }] },
              { beat: 2.5, type: "pluck", notes: [{ string: 4, fret: 2 }] },
              { beat: 3.0, type: "arpeggio", notes: [{ string: 6, fret: 3 }, { string: 4, fret: 0 }, { string: 3, fret: 0 }, { string: 2, fret: 0 }, { string: 1, fret: 3 }] },
            ],
          },
          {
            title: "右手掌根制音强力律动（Palm Mute）",
            desc: "前两拍掌根轻贴琴桥闷音蓄力，后两拍松开扫弦展开。",
            bpm: 108,
            events: [
              { beat: 0, type: "mute", notes: [{ string: 6, fret: 3 }, { string: 5, fret: 5 }] },
              { beat: 0.5, type: "mute", notes: [{ string: 6, fret: 3 }, { string: 5, fret: 5 }] },
              { beat: 1.0, type: "mute", notes: [{ string: 6, fret: 3 }, { string: 5, fret: 5 }] },
              { beat: 1.5, type: "mute", notes: [{ string: 6, fret: 3 }, { string: 5, fret: 5 }] },
              { beat: 2.0, type: "strum_down", notes: [{ string: 6, fret: 3 }, { string: 5, fret: 5 }, { string: 4, fret: 5 }] },
              { beat: 3.0, type: "strum_down", notes: [{ string: 6, fret: 3 }, { string: 5, fret: 5 }, { string: 4, fret: 5 }] },
            ],
          },
        ],
      },
    ],
  },

  // ================= STAGE 04: 山口和也进阶与即兴 =================
  {
    id: "root-string-voicings",
    num: "10",
    stageId: "stage-4",
    book: "yamaguchi",
    bookLabel: "山口和也 第1、4章",
    readTime: "5 分钟",
    icon: "🗺️",
    title: "全指板根音配置体系",
    tagline: "以 6 弦、5 弦、4 弦根音为核心的可移动指型，减少换和弦时的把位移动。",
    tags: ["根音配置", "山口和也", "多把位", "就近连接"],
    sections: [
      {
        heading: "一、按根音弦分类的就近把位连接",
        paragraphs: [
          "如果每个和弦只熟悉一种开放按法，遇到连续转调时左手容易大幅跳跃。更高效的体系是按**根音所在琴弦**整理可移动指型：**6 弦根音（低音厚实）、5 弦根音（声部均衡）、4 弦根音（1–4 弦精简声部）**。",
          "在工作台上方的和弦图中点击 **`⇄`** 即可切换同一和弦的不同把位。点击下方卡片对比同一和弦在不同根音弦上的音色：",
        ],
        chords: [
          { symbol: "Gmaj7 (6弦根音)", formula: "R(6弦3品) - 7 - 3 - 5", notes: "G F# B D", desc: "6弦3品爵士/R&B 经典按法（免横按！）", voicing: { frets: [3, -1, 4, 4, 3, -1], fingers: [1, 0, 3, 4, 2, 0], base_fret: 3 } },
          { symbol: "Gmaj7 (5弦根音)", formula: "R(5弦10品) - 5 - 7 - 3", notes: "G D F# B", desc: "5弦10品高把位温暖共鸣", voicing: { frets: [-1, 10, 12, 11, 12, 10], fingers: [0, 1, 3, 2, 4, 1], base_fret: 10, barre: { fret: 10, from_string: 5, to_string: 1 }, is_barre: true } },
          { symbol: "Gmaj7 (4弦根音)", formula: "R(4弦5品) - 5 - 7 - 3", notes: "G D F# B", desc: "1–4弦精简 Drop-2 配置，通透明亮", voicing: { frets: [-1, -1, 5, 7, 7, 7], fingers: [0, 0, 1, 2, 3, 4], base_fret: 5 } },
          { symbol: "Am7 (6弦根音)", formula: "R(6弦5品) - ♭7 - ♭3 - 5", notes: "A G C E", desc: "6弦5品轻松拇指/食指抓按，极适合拍弦", voicing: { frets: [5, -1, 5, 5, 5, -1], fingers: [1, 0, 2, 3, 4, 0], base_fret: 5 } },
          { symbol: "Am7 (4弦根音)", formula: "R(4弦7品) - 5 - ♭7 - ♭3", notes: "A E G C", desc: "1–4弦精简高把位声部", voicing: { frets: [-1, -1, 7, 9, 8, 8], fingers: [0, 0, 1, 4, 2, 3], base_fret: 7 } },
        ],
      },
    ],
  },

  {
    id: "tensions-and-rootless",
    num: "11",
    stageId: "stage-4",
    book: "yamaguchi",
    bookLabel: "山口和也 第2章 × 陈飞 第11章",
    readTime: "6 分钟",
    icon: "💎",
    title: "引伸音（9 / 11 / 13）与省略根音",
    tagline: "理解低音根音与上层三和弦的叠加等价关系，以及高把位省略 5 音与根音的按法。",
    tags: ["引伸音", "省略根音", "Rootless", "Self Control解析"],
    sections: [
      {
        heading: "一、低音根音与上层三和弦的叠加等价律",
        paragraphs: [
          "在吉他声部编排中，**省略根音和弦（Rootless Voicing）**有一条非常实用的叠加规律：小七和弦等于「根音 + 上方小三度大三和弦」，大七和弦等于「根音 + 上方大三度小三和弦」。",
          "例如低音弹 `Bb`、高音弦抓 `Db` 三和弦时，合成为 **`Bbm7`**；低音弹 `Ab`、高音弦抓 `Cm` 三和弦时，合成为 **`Abmaj7`**。点击下方图解对比「只听上层」与「叠入低音」的区别：",
        ],
        diagram: "rootless_synthesis_diagram",
      },
      {
        heading: "二、引伸音（9 / 11 / 13）与省略 5 音原则",
        paragraphs: [
          "左手手指数量有限，想同时按出 7 音与 9/13 音时，实用取舍原则是：**优先省略对色彩影响最小的纯五度（5 音）**，保留 3 音、7 音与 9/13 特征音：",
        ],
        chords: [
          { symbol: "Cadd9", formula: "1 - 3 - 5 - 9（无7音）", notes: "C E G D", desc: "清澈民谣万金油（直接升级 C）", voicing: { frets: [-1, 3, 2, 0, 3, 0], fingers: [0, 2, 1, 0, 3, 0], base_fret: 1 } },
          { symbol: "Cmaj9", formula: "1 - 3 - 7 - 9（省5音）", notes: "C E B D", desc: "Neo-Soul / City Pop 梦幻主和弦", voicing: { frets: [-1, 3, 2, 4, 3, -1], fingers: [0, 2, 1, 4, 3, 0], base_fret: 1 } },
          { symbol: "Dm9", formula: "1 - ♭3 - ♭7 - 9（省5音）", notes: "D F C E", desc: "R&B 与 Neo-Soul 常用二级和弦", voicing: { frets: [-1, 5, 3, 5, 5, -1], fingers: [0, 2, 1, 3, 4, 0], base_fret: 3 } },
          { symbol: "G13", formula: "1 - ♭7 - 3 - 13（省5音）", notes: "G F B E", desc: "温暖优雅的爵士属十三", voicing: { frets: [3, -1, 3, 4, 5, -1], fingers: [1, 0, 2, 3, 4, 0], base_fret: 3 } },
          { symbol: "E7(#9)", formula: "1 - 3 - ♭7 - #9", notes: "E G# D G", desc: "经典 Hendrix 和弦，Funk 抓耳张力", voicing: { frets: [-1, 7, 6, 7, 8, -1], fingers: [0, 2, 1, 3, 4, 0], base_fret: 6 } },
        ],
      },
    ],
  },

  {
    id: "open-strings-and-modes",
    num: "12",
    stageId: "stage-4",
    book: "chenfei",
    bookLabel: "山口和也 第3–4章 × 陈飞 第12–21章",
    readTime: "6 分钟",
    icon: "🌊",
    title: "开放空弦、旋律高音与常用调式",
    tagline: "保留 1–2 弦空弦营造声部层次，并对照 12 品指板熟悉五声音阶、蓝调与教会调式。",
    tags: ["开放和弦", "Top Note", "五声音阶", "蓝调", "教会调式"],
    sections: [
      {
        heading: "一、保留 1–2 弦空弦与旋律高音（Top Note）",
        paragraphs: [
          "将高把位大横按的食指略微抬起，保留 1 弦 (e) 和 2 弦 (B) 空弦共鸣，能得到更开阔清亮的音响；同时让相邻和弦的**最高音（Top Note）**连成平滑旋律，是指弹编配中常用的声部处理手法：",
        ],
        chords: [
          { symbol: "开放 Badd11", formula: "7品指型 + 1/2空弦", notes: "B F# B D# E", desc: "高把位放开 1–2 弦空弦共鸣", voicing: { frets: [7, 9, 9, 8, 0, 0], fingers: [1, 3, 4, 2, 0, 0], base_fret: 7 } },
          { symbol: "开放 Aadd9", formula: "5品指型 + 1/2空弦", notes: "A E A C# B E", desc: "同指型平移至 7 品接 Badd11", voicing: { frets: [5, 7, 7, 6, 0, 0], fingers: [1, 3, 4, 2, 0, 0], base_fret: 5 } },
          { symbol: "Em7 (固定高音)", formula: "保留 1/2 弦 3 品", notes: "E B D G D G", desc: "与 G、Cadd9、Dsus4 顺滑连接", voicing: { frets: [0, 2, 2, 0, 3, 3], fingers: [0, 1, 2, 0, 3, 4], base_fret: 1 } },
          { symbol: "Fmaj7(#11) 开放", formula: "保留 1/2 弦空弦", notes: "F C E B E", desc: "常见于日系指弹与独立民谣", voicing: { frets: [-1, -1, 3, 2, 0, 0], fingers: [0, 0, 3, 2, 0, 0], base_fret: 1 } },
        ],
      },
      {
        heading: "二、十二品音阶与教会调式指板对照",
        paragraphs: [
          "以下整理了五声音阶、蓝调、教会七调式与和声小调的指板分布。记忆调式时，不必孤立背诵七套指法，只需记住各调式相对自然大小调的特征变化音（图中青绿色标点）。点击指板品位即可单音发声：",
        ],
        interactiveType: "scales",
        callout: {
          title: "对称与色彩音阶参考",
          text: "**全音阶**（相邻全音）多用于增和弦与悬疑过渡；**半全减音阶**（半–全交替）适配 `7(♭9/#9)` 属七和弦；**半音阶**常用于经过音包围目标和弦内音（如 `D# → F → E` 落向 3 音 E）。",
        },
      },
    ],
  },
];
