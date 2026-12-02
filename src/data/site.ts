export const site = {
  name: "Group MobyDick",
  groupName: "MobyDick",
  url: "https://longquach45.github.io/DL261-Assignments/",
  repository: "https://github.com/LongQuach45/DL261-Assignments",
  course: "Deep Learning and Its Applications",
  code: "CO3133",
  semester: "Semester-261",
  instructor: "Le Thanh Sach",
  institution: "Ho Chi Minh City University of Technology – VNU-HCM",
  faculty: "Faculty of Computer Science and Engineering"
} as const;

export const members = [
  { name: "Le Quoc Binh", id: "2352117", role: "Pipeline, CNN/ViT, extensions", github: "https://github.com/harbinger-ux" },
  { name: "Quach Kien Long", id: "2352698", role: "Data/EDA, Linear/MLP models", github: "https://github.com/LongQuach45" },
  { name: "Le Thanh Lam", id: "2252421", role: "LSTM/GRU and robustness", github: "https://github.com/lamlethanh5555" },
  { name: "To Nha Vy", id: "2353360", role: "Error analysis, XAI, report/pages", github: "https://github.com/vy175" }
] as const;

export const external = {
  a1Source: `${site.repository}/tree/main/assignments/assignment-1/source`,
  a1Readme: `${site.repository}/blob/main/assignments/assignment-1/source/README.md`,
  a1Results: `${site.repository}/tree/main/assignments/assignment-1/source/results`,
  a1Ai: `${site.repository}/blob/main/assignments/assignment-1/source/AI_USAGE.md`,
  a1Report: `${site.repository}/blob/main/assignments/assignment-1/report/assignment-1-final-report.pdf`,
  a1Slides: `${site.repository}/blob/main/assignments/assignment-1/slide/assignment-1-presentation-slides.pdf`,
  a1Video: "https://youtu.be/Wbq5g0MIwDk",
  a2Source: `${site.repository}/tree/main/assignments/assignment-2/source`,
  a2Readme: `${site.repository}/blob/main/assignments/assignment-2/source/README.md`,
  a2Metadata: `${site.repository}/blob/main/assignments/assignment-2/source/reproducibility.json`,
  a2Results: `${site.repository}/tree/main/assignments/assignment-2/source/results`,
  a2Ai: `${site.repository}/blob/main/assignments/assignment-2/source/AI_USAGE.md`,
  a2Proposal: `${site.repository}/blob/main/assignments/assignment-2/proposal/dataset.md`,
  a2Report: `${site.repository}/blob/main/assignments/assignment-2/report/assignment-2-final-report.pdf`,
  a2Slides: `${site.repository}/blob/main/assignments/assignment-2/slide/assignment-2-presentation-slides.pdf`,
  a2Video: "https://www.youtube.com/watch?v=HHNRGS3sljo",
  a3Readme: `${site.repository}/blob/main/assignments/assignment-3/source/README.md`,
  a3Proposal: `${site.repository}/blob/main/assignments/assignment-3/proposal/dataset.md`,
  a3Source: `${site.repository}/tree/main/assignments/assignment-3/source`,
  a3Results: `${site.repository}/tree/main/assignments/assignment-3/source/results`,
  a3Metadata: `${site.repository}/blob/main/assignments/assignment-3/source/reproducibility.json`,
  a3Ai: `${site.repository}/blob/main/assignments/assignment-3/source/AI_USAGE.md`,
  a3Report: `${site.repository}/blob/main/assignments/assignment-3/report/assignment-3-final-report.pdf`,
  a3Slides: `${site.repository}/blob/main/assignments/assignment-3/slide/assignment-3-presentation-slides.pdf`,
  a3Video: "https://youtu.be/Ei2-dk5hp_8",
  rootAi: `${site.repository}/blob/main/AI_USAGE.md`
} as const;

export const aiSummaries = [
  {
    assignment: "Assignment 1",
    tool: "Google Gemini + OpenAI Codex (GPT-6.1 Sol)",
    summary: "Four documented Gemini uses supported visualizations, CSV formatting, robustness analysis, and report typesetting; Codex assisted with final-report consistency and publication review.",
    verification: "Verified against official documentation, generated outputs, committed result CSVs, and the rendered final report.",
    href: external.a1Ai
  },
  {
    assignment: "Assignment 2",
    tool: "Google Gemini + OpenAI Codex (GPT-6.1 Sol)",
    summary: "Gemini use is confirmed across M1–M3, with four detailed M2/M3 records for implementation and analysis. Codex assisted with final-report editing, consistency checks, and layout review.",
    verification: "Verified against official documentation, manifests, committed result CSVs, repository metadata, and the rendered final report.",
    href: external.a2Ai
  },
  {
    assignment: "Assignment 3",
    tool: "Google Gemini + OpenAI Codex (GPT-6.1 Sol)",
    summary: "Four group-confirmed Gemini records cover Le Quoc Binh—data/EDA; Quach Kien Long—models/training and MPS compute; Le Thanh Lam—ablation/modality analysis; To Nha Vy—qualitative results/documentation. A separate Codex record covers implementation, experiment execution, testing and repository review.",
    verification: "Source documentation, manifests, predictions, checkpoint hashes, CSVs, tests and local builds support recorded project checks.",
    href: external.a3Ai
  },
  {
    assignment: "Course website",
    tool: "OpenAI Codex (GPT-6.1 Sol)",
    summary: "Supported website structure, content presentation, and static-site implementation.",
    verification: "Student review against the handbook, repository artifacts, local builds, and deployed-page checks.",
    href: external.rootAi
  }
] as const;
