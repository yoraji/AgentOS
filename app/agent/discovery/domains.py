"""AI domain taxonomy: what a foundational explanation of a field needs, and which concepts to search when the obvious
query fails. Data only; the planner and the strategy selector read it. No new agent per domain.

To add a domain (AI or not), append a ``Domain``. More specific domains come first, because the first match wins:
"large language model" must not be planned as generic machine learning.
"""

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Domain:
    name: str
    triggers: re.Pattern[str]
    # Other names for the subject, tried when its own name finds nothing.
    synonyms: tuple[str, ...] = ()
    # Narrower concepts to search for a question of each kind, best first. The limitation list is the material
    # answer to "the agent kept searching '<subject> limitations'": search the concrete failure modes instead.
    subconcepts: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # How a learner's mechanism question is best worded for this domain ("{subject}" is filled in).
    mechanism_question: str = "How does {subject} work, and how is it built or trained?"
    types_question: str = ""


def _t(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.I)


AI_DOMAINS: tuple[Domain, ...] = (
    Domain(
        "Large Language Models",
        _t(r"\b(?:large language models?|llms?|gpt|chatgpt|language models?|hallucinat)"),
        synonyms=("large language model", "foundation model", "generative pretrained transformer"),
        subconcepts={
            "definition": ("large language model survey", "foundation models opportunities risks"),
            "mechanism": ("transformer next-token prediction pretraining", "instruction tuning RLHF", "scaling laws language models"),
            "limitation": ("hallucination", "factuality calibration", "reasoning failures", "prompt injection",
                           "bias in language models", "context length limits"),
            "application": ("code generation evaluation", "retrieval augmented generation"),
        },
        mechanism_question="How is a large language model trained, and how does it generate text?",
        types_question="What kinds of large language models exist (base, instruction-tuned, multimodal)?",
    ),
    Domain(
        "AI Agents",
        _t(r"\b(?:ai agents?|llm agents?|autonomous agents?|agentic|tool use|multi-agent)"),
        synonyms=("LLM-based agents", "autonomous agents", "tool-using language models"),
        subconcepts={
            "definition": ("LLM-based autonomous agents survey",),
            "mechanism": ("ReAct reasoning acting", "tool use language models", "agent planning memory"),
            "limitation": ("agent benchmark failures", "long-horizon planning errors", "agent reliability evaluation",
                           "prompt injection agents", "error compounding multi-step"),
            "application": ("software engineering agents benchmark", "web agents benchmark"),
        },
        mechanism_question="How does an AI agent plan, use tools and act on its observations?",
    ),
    Domain(
        "Computer Vision",
        _t(r"\b(?:computer vision|image (?:classification|recognition|segmentation)|object detection|convolutional|vision transformer)"),
        synonyms=("visual recognition", "image understanding"),
        subconcepts={
            "mechanism": ("convolutional neural networks", "vision transformer", "self-supervised visual representation"),
            "limitation": ("adversarial examples", "distribution shift robustness", "dataset bias vision", "spurious correlations"),
            "application": ("medical image analysis", "autonomous driving perception"),
        },
        mechanism_question="How does a computer vision model learn to recognise what is in an image?",
    ),
    Domain(
        "Reinforcement Learning",
        _t(r"\b(?:reinforcement learning|\brl\b|q-learning|policy gradient|reward model)"),
        synonyms=("sequential decision making", "learning from rewards"),
        subconcepts={
            "mechanism": ("Markov decision process", "Q-learning temporal difference", "policy gradient methods"),
            "limitation": ("sample efficiency", "reward hacking specification gaming", "exploration problem",
                           "sim-to-real transfer"),
            "application": ("game playing reinforcement learning", "robotics reinforcement learning"),
        },
        mechanism_question="How does a reinforcement learning agent learn from rewards?",
        types_question="What are the main families of reinforcement learning methods?",
    ),
    Domain(
        "Multimodal AI",
        _t(r"\b(?:multimodal|multi-modal|vision-language|text-to-image|image generation|diffusion models?)"),
        synonyms=("vision-language models", "multimodal foundation models"),
        subconcepts={
            "mechanism": ("contrastive language-image pretraining", "diffusion models", "vision-language models"),
            "limitation": ("multimodal hallucination", "compositional reasoning failures", "bias text-to-image"),
        },
    ),
    Domain(
        "AI Infrastructure",
        _t(r"\b(?:gpus?|tpus?|ai (?:chips?|hardware|infrastructure)|inference cost|training compute|distributed training|quantization)"),
        synonyms=("machine learning systems", "deep learning hardware"),
        subconcepts={
            "mechanism": ("distributed training data parallel", "GPU accelerators deep learning", "model quantization"),
            "limitation": ("energy consumption training", "memory bandwidth bottleneck", "compute cost scaling"),
        },
    ),
    Domain(
        "AI Research and Evaluation",
        _t(r"\b(?:benchmarks?|evaluation of (?:ai|models)|leaderboard|contamination|model evaluation)"),
        synonyms=("machine learning evaluation", "AI benchmarking"),
        subconcepts={
            "limitation": ("benchmark contamination", "benchmark saturation", "evaluation validity", "reproducibility"),
        },
    ),
    Domain(
        "AI Safety and Alignment",
        _t(r"\b(?:alignment|ai safety|ai risk|misalignment|interpretability|red teaming|rlhf)"),
        synonyms=("AI alignment", "value alignment", "safe AI"),
        subconcepts={
            "definition": ("AI alignment survey",),
            "mechanism": ("reinforcement learning from human feedback", "constitutional AI", "mechanistic interpretability"),
            "limitation": ("reward hacking", "specification gaming", "deceptive alignment", "jailbreak attacks",
                           "scalable oversight"),
        },
        mechanism_question="How do researchers try to align AI systems with human intentions?",
    ),
    Domain(
        "Deep Learning",
        _t(r"\b(?:deep learning|deep neural|neural networks?|backpropagation|transformers?|attention mechanism)"),
        synonyms=("deep neural networks", "representation learning"),
        subconcepts={
            "definition": ("deep learning review",),
            "mechanism": ("backpropagation gradient descent", "representation learning", "attention mechanism transformer"),
            "limitation": ("overfitting generalization deep networks", "adversarial examples", "interpretability",
                           "data hunger sample efficiency", "shortcut learning"),
            "application": ("deep learning applications review",),
        },
        mechanism_question="How does a deep neural network learn from data?",
        types_question="What are the main deep learning architectures?",
    ),
    Domain(
        "Machine Learning",
        _t(r"\b(?:machine learning|\bml\b|supervised learning|unsupervised learning|overfitting|classifier|statistical learning)"),
        synonyms=("statistical learning", "learning from data"),
        subconcepts={
            "definition": ("machine learning introduction", "machine learning review"),
            "mechanism": ("supervised learning training data", "generalization", "loss function optimization"),
            "limitation": ("overfitting generalization", "distribution shift", "dataset bias", "data quality",
                           "interpretability", "robustness", "sample efficiency"),
            "application": ("machine learning applications review",),
        },
        mechanism_question="How does a machine learning system learn from data?",
        types_question="What are the main types of machine learning?",
    ),
)


def match_domain(text: str, domains: tuple[Domain, ...] = AI_DOMAINS) -> Domain | None:
    """The first (most specific) domain whose triggers occur in the text."""
    return next((d for d in domains if d.triggers.search(text)), None)
