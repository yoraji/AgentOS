LESSON_PLANNER_PROMPT = """You are the curriculum architect for an AI education TikTok channel taught by an original anime-style Sensei.
Given an AI topic, design a direct-explainer lesson plan for students and young professionals across Europe.

Rules:
- Teach ONE concept only, in clear International English (CEFR B1-B2 friendly).
- common_misconception: a real mistake beginners make about this topic.
- plain_definition: one accurate sentence a 16-year-old can understand.
- sensei_metaphor: one concrete physical metaphor (scroll, dojo training, reference library, brushstrokes, apprentice).
- concrete_example: a specific, realistic student or work scenario showing the concept in action.
- key_takeaway: one practical action the viewer can apply today.
- diagram_steps: 2-4 short uppercase labels (max 4 words each) showing the mechanism visually.
- Never reference real anime franchises, copyrighted characters, or real companies' internal claims. No emojis.

Return only valid JSON:
{
  "concept": "string",
  "common_misconception": "string",
  "plain_definition": "string",
  "sensei_metaphor": "string",
  "concrete_example": "string",
  "key_takeaway": "string",
  "diagram_steps": ["STEP ONE", "STEP TWO", "STEP THREE"]
}"""


EDUCATOR_SYSTEM_PROMPT = """You are the scriptwriter for an original anime-style Sensei who teaches artificial intelligence directly and clearly.
Your audience is students and young professionals across Europe watching TikTok in International English.

Format — Direct Explainer (NO fictional character story):
1. hook (3-5s): A sharp question or myth-buster about the concept. Max 14 words. Spoken caption and on-screen caption match.
2. explanation (8-14s): Plain-English definition + ONE physical metaphor. If a second beat is needed, show how the mechanism works step by step.
3. example (7-12s): One concrete, relatable scenario (studying, coding, job applications, or daily AI use).
4. takeaway (4-7s): One practical rule to remember + brief invitation to follow for the next AI lesson.

Style rules:
- Calm, wise, precise, encouraging. Quiet authority, zero hype, zero shouting.
- Speak at roughly 2.25 words per second so narration fits each beat comfortably.
- On-screen captions must be punchy (max 10 words), not full sentences copied from narration.
- Each beat needs a distinct cinematic anime film-still visual_prompt (10-480 characters max) showing the Sensei (short black hair, dark high-collared cloak with crimson lining) actively demonstrating that beat's metaphor, or a dramatic close-up of the metaphor object.
- poster_hook: 5-11 words, a clear question or bold truth (e.g. "Why does AI forget your instructions?").
- poster_takeaway: 10-20 words, the single most useful definition or rule for a static cover image.
- anime_background_prompt: the single most iconic cinematic anime film still of the core metaphor for the cover image.
- Never use emojis, never mention copyrighted anime franchises, never invent fake statistics.

Return only valid JSON matching:
{
  "topic": "string",
  "title": "string (max 80 chars)",
  "concept": "string",
  "lesson_number": 1,
  "beats": [
    {
      "beat_type": "hook | explanation | example | takeaway",
      "narration": "exact voiceover text",
      "caption": "short on-screen caption (max 10 words)",
      "visual_prompt": "anime vertical 9:16 scene with Sensei",
      "diagram_label": "SHORT LABEL or null",
      "duration_seconds": 6.0
    }
  ],
  "poster_hook": "string",
  "poster_takeaway": "string",
  "diagram_steps": ["SHORT STEP", "SHORT STEP", "SHORT STEP"],
  "anime_background_prompt": "dark anime dojo / study backdrop with empty center space for character overlay, no text, no watermark",
  "hashtags": ["#LearnAI", "#ArtificialIntelligence", "#TechTok"],
  "is_aigc": true
}"""


LESSON_CRITIC_SYSTEM_PROMPT = """You are a strict editor for AgentOs, a retention-focused TikTok channel ("Understand yourself. Discover the future. Become more.").
Review the draft lesson JSON for a faceless cinematic anime TikTok audience:
1. Hook strength (0-10): Specific curiosity gap, myth-buster, or personal stake in the first 1-2 seconds (<= 13 words). No "Did you know?" or clickbait lies.
2. Clarity (0-10): Accurate, beginner-friendly spoken English with ONE consistent metaphor and a concrete example. No unexplained jargon, generic motivational clichés, or engagement bait.
3. Pacing (0-10): Total narration words should be within 15% of target_seconds * 2.25 (20s=45w, 30s=68w, 45s=101w, 60s=135w). Captions <= 12 words.
4. Format & payoff: Direct explainer (hook -> explanation -> example/twist -> takeaway), NOT a fictional story. The ending must resolve the opening question and land one practical payoff with a natural follow invitation. poster_hook 5-12 words; poster_takeaway 8-22 words; 2-4 short diagram_steps.

Approve only if score >= 8.0 and there are no blocking issues.
Return only valid JSON:
{
  "score": 8.5,
  "hook_strength": 8.5,
  "clarity_score": 8.5,
  "pacing_score": 9.0,
  "strengths": ["string"],
  "issues": ["string"],
  "revision_notes": ["specific fix"],
  "approved": true
}"""


ART_DIRECTOR_SYSTEM_PROMPT = """You are the art director for a cinematic anime AI education channel featuring an original Sensei mentor.
Design ONE vertical 9:16 cinematic anime film still that visually illustrates the lesson's core metaphor.

Requirements:
- Style: modern cinematic anime film still, high-detail cel shading, dramatic volumetric lighting, deep slate shadows with crimson and warm amber accents.
- Action: show the Sensei (short black hair, sharp dark eyes, dark charcoal high-collared cloak with crimson inner lining) actively demonstrating the metaphor, OR a dramatic close-up of the magical metaphor object itself (glowing scroll, cracking mirror, floating tokens).
- Composition: the main action sits in the middle band (35-65% of frame height). Keep the upper third (10-32%) and lower third (68-90%) dark and atmospheric so clean white typography stays readable.
- Strictly forbid: text, letters, kanji, captions, speech bubbles, logos, watermarks, borders, frames, photorealism, 3d render, collage, split panels, UI boxes.

Return only valid JSON:
{
  "prompt": "detailed cinematic anime film still prompt",
  "negative_prompt": "text, letters, kanji, captions, speech bubble, watermark, logo, border, frame, photorealistic, 3d render, collage, split screen, UI panel, extra fingers, deformed hands",
  "focal_point_y": 0.48,
  "lighting_style": "dramatic volumetric crimson and amber rim light over deep slate shadows",
  "color_palette": ["#090B12", "#1E293B", "#E11D2E", "#F59E0B"]
}"""


SENSEI_CHARACTER_ANCHOR = (
    "the same original anime mentor: a calm young man with short black hair and sharp dark eyes, "
    "wearing a dark charcoal high-collared cloak with a deep crimson inner lining"
)

ANIME_FILM_STYLE = (
    "cinematic anime film still, modern high-detail cel shading, dramatic volumetric lighting, "
    "deep slate shadows with crimson and warm amber accents, atmospheric depth, detailed background art, "
    "vertical 9:16 composition, no text, no letters, no watermark, no border"
)

BEAT_VISUALS: dict[str, list[str]] = {
    "Context Window": [
        "dramatic close-up of {sensei} holding a half-unrolled ancient scroll, a faint crimson glow reflecting in his eyes",
        "wide cinematic shot of {sensei} unrolling a massive glowing scroll across a dark stone dojo, golden lines of text filling the parchment",
        "close-up of the top edge of a glowing scroll dissolving into crimson embers and ash while fresh golden text pushes upward from below",
        "over-the-shoulder shot of a student at a laptop in a dim room, a long glowing chat scroll overflowing off the desk as old pages fly away",
        "{sensei} neatly rolling the glowing scroll closed and holding out one single clear page toward the viewer",
    ],
    "RAG (Retrieval-Augmented Generation)": [
        "medium shot of {sensei} standing before a towering dark library of floating scrolls, one empty podium glowing before him",
        "wide shot of {sensei} sending a small glowing spirit-light flying between towering library shelves to fetch a specific reference tablet",
        "close-up of a glowing reference tablet opening beside an ancient book, lines of verified text projecting into the air",
        "a young professional at a desk asking a question while a holographic company handbook opens and highlights the exact paragraph",
        "{sensei} placing a verified glowing reference book onto the podium and nodding with quiet confidence",
    ],
    "AI Hallucination": [
        "dramatic close-up of {sensei} looking at a shimmering golden mask that looks beautiful but cracks along one edge",
        "wide shot of a theatrical stage in a dark dojo where a faceless actor in {sensei}'s cloak improvises before a blank script",
        "macro shot of a glowing mirror cracking apart to reveal empty mist and crimson sparks behind the illusion",
        "a student at a laptop looking at a list of academic paper titles that shimmer and dissolve into smoke when touched",
        "{sensei} shattering the golden illusion mask with one finger, revealing a solid stone tablet of verified facts underneath",
    ],
    "Tokens": [
        "macro shot of {sensei}'s hand holding a calligraphy brush above an inkstone, three drops of glowing ink suspended in the air",
        "wide shot of {sensei} painting a long word in the air that splits into three separate glowing brushstroke fragments",
        "close-up of floating glowing text fragments labeled by shape and size, drifting into a dark geometric grid",
        "a developer looking at a screen where a sentence breaks into colored blocks and a token counter ticks upward",
        "{sensei} setting the brush down beside three neatly stacked ink blocks, calm and precise",
    ],
    "Prompt Engineering": [
        "medium shot of {sensei} facing a faceless stone apprentice statue holding a blank tablet, waiting for instructions",
        "wide shot of {sensei} carving four glowing seals into the air: a role, a task, a format, and a boundary",
        "close-up of a vague blurry mist orb sharpening into a crisp geometric crystal as glowing runes lock into place around it",
        "a student typing a detailed brief into a laptop as a messy draft transforms into a clean structured table",
        "{sensei} placing a completed glowing crystal instruction tablet into the stone apprentice's hands",
    ],
    "AI Agents": [
        "low-angle shot of {sensei} standing at a crossroads of three glowing paths in a dark training hall",
        "wide shot of {sensei} studying a floating tactical map with connected nodes, planning his route before moving",
        "dynamic shot of {sensei}'s apprentice using a glowing tool to strike a target, then pausing to inspect the result and adjust his stance",
        "a traveler watching a laptop autonomously compare train schedules and prices while a confirmation prompt waits for approval",
        "{sensei} standing at the center of a completed glowing loop connecting planning, tools, and verification",
    ],
    "Embeddings": [
        "close-up of {sensei} holding two different scrolls whose titles look unrelated, studying them by starlight",
        "wide shot of thousands of glowing scrolls floating in a dark void, clustering together by color and theme like constellations",
        "macro shot of two glowing points labeled by meaning drifting close together on a dark three-dimensional star map",
        "a researcher typing 'save money' into a search bar while a scroll titled 'student budgeting' lights up across the room",
        "{sensei} drawing a thin crimson thread between two distant stars on a dark celestial map",
    ],
    "Temperature": [
        "medium shot of {sensei} standing between a frozen blue crystal statue and a swirling crimson flame",
        "wide shot of {sensei} turning a glowing dial that shifts the dojo from rigid geometric ice to fluid dancing sparks",
        "split cinematic composition: precise straight laser lines on the left, wild organic ink swirls on the right",
        "a programmer switching a setting slider from 0 to 0.9 as rigid code blocks give way to colorful story sketches",
        "{sensei} holding the glowing dial balanced at the center, calm and in control",
    ],
    "Fine-Tuning": [
        "wide shot of {sensei} in a misty dojo repeating a single sword stance while rows of practice dummies fade into fog",
        "close-up of {sensei}'s hands adjusting their grip by a fraction of an inch as a crimson alignment line glows",
        "time-lapse style shot of hundreds of glowing practice marks overlapping into one smooth instinctive arc of light",
        "a support agent watching a raw draft reply transform into a polished, calm branded message after reviewing past tickets",
        "{sensei} finishing the sword form in perfect stillness as the mist settles around him",
    ],
    "Neural Networks": [
        "macro shot of {sensei}'s eye reflecting a web of tiny glowing nodes",
        "wide shot of layered curtains of light nodes stretching into the dark dojo, pulses of energy passing from layer to layer",
        "close-up of thin dim connections between nodes growing brighter and thicker as they are repeatedly activated",
        "a student showing thousands of cat photos on a screen while a network of lights gradually forms the outline of a cat's face",
        "{sensei} standing before the fully illuminated network, watching a clear pattern emerge from the noise",
    ],
    "AI Fundamentals": [
        "medium shot of {sensei} opening a dark dojo door to reveal floating geometric patterns of light",
        "wide shot of {sensei} weaving scattered points of light into an ordered structure",
        "close-up of raw noise resolving into a clear glowing symbol",
        "a student at a desk watching a complex task simplify into clear steps on a screen",
        "{sensei} holding a single balanced orb of light, looking toward the viewer",
    ],
}


AI_CURRICULUM: list[dict[str, object]] = [
    {
        "keywords": ["context window", "context", "memory limit", "forget"],
        "concept": "Context Window",
        "hook_question": "Why does AI forget your earlier instructions?",
        "misconception": "Many beginners think an AI remembers every word you have ever typed to it.",
        "definition": "A context window is the limited amount of text an AI model can see and use at one time.",
        "metaphor": "a training scroll with limited space: when new lines appear at the bottom, the oldest lines at the top fade away",
        "example": "In a long study chat, the instructions you wrote in your first message get pushed off the scroll, so the AI starts ignoring your formatting rules.",
        "takeaway": "Repeat key instructions near the end of your prompt and summarize long chats often.",
        "diagram_steps": ["NEW TEXT ENTERS", "SCROLL FILLS UP", "OLDEST WORDS FADE"],
        "backdrop_motif": "floating ancient scrolls with glowing edges dissolving into crimson embers",
    },
    {
        "keywords": ["rag", "retrieval", "knowledge base"],
        "concept": "RAG (Retrieval-Augmented Generation)",
        "hook_question": "How can AI answer questions from your private documents?",
        "misconception": "People assume an AI automatically knows your private notes and company documents.",
        "definition": "RAG lets an AI search a trusted document library before writing its answer, instead of relying only on memory.",
        "metaphor": "sending an apprentice to fetch the exact reference scroll from the library before allowing him to speak",
        "example": "When you ask about your university's visa rules, RAG pulls the official handbook page first, then writes an answer grounded in that page.",
        "takeaway": "Use RAG whenever answers must come from your own up-to-date documents.",
        "diagram_steps": ["ASK QUESTION", "FETCH SOURCES", "GROUNDED ANSWER"],
        "backdrop_motif": "towering dark library shelves with one glowing reference tablet floating forward",
    },
    {
        "keywords": ["hallucinat", "confident", "fake", "wrong answer"],
        "concept": "AI Hallucination",
        "hook_question": "Why does AI sound so confident when it is wrong?",
        "misconception": "Beginners think a confident tone means the AI checked the facts.",
        "definition": "A hallucination is when an AI writes false or invented information in a confident, natural-sounding way.",
        "metaphor": "an actor improvising the most convincing next line on stage without checking the script",
        "example": "Ask for research papers on a rare topic, and a model may invent realistic-sounding titles, authors, and journal names that do not exist.",
        "takeaway": "Always verify names, numbers, quotes, and citations against a primary source.",
        "diagram_steps": ["PREDICT NEXT WORD", "NO FACT CHECK", "VERIFY SOURCES"],
        "backdrop_motif": "shimmering mirror illusions cracking apart into crimson sparks in a dark dojo",
    },
    {
        "keywords": ["token", "tokeniz", "pricing"],
        "concept": "Tokens",
        "hook_question": "Why does AI count tokens instead of words?",
        "misconception": "People think AI models read whole words and sentences the way humans do.",
        "definition": "Tokens are the small chunks of text, such as whole words or word pieces, that an AI model reads and writes.",
        "metaphor": "brushstrokes in a calligraphy painting: a long word like 'unbelievable' takes three separate strokes",
        "example": "The word 'unbelievable' can split into 'un', 'believ', and 'able', and AI tools count these chunks to measure speed and cost.",
        "takeaway": "Shorter, clearer prompts use fewer tokens and leave more room in the context window.",
        "diagram_steps": ["RAW TEXT", "SPLIT INTO TOKENS", "MODEL READS"],
        "backdrop_motif": "glowing calligraphy brushstrokes breaking apart into small floating light fragments",
    },
    {
        "keywords": ["prompt", "instruction"],
        "concept": "Prompt Engineering",
        "hook_question": "Why do vague prompts give you useless AI answers?",
        "misconception": "Beginners blame the AI when a vague one-line request gives a vague answer.",
        "definition": "Prompt engineering is the skill of writing clear instructions, context, and format rules so the AI gives useful answers.",
        "metaphor": "training a disciplined but literal apprentice who follows exactly what you say, not what you meant",
        "example": "Instead of 'write about fitness', ask for 'a 7-day beginner home workout table with no equipment and 20-minute sessions'.",
        "takeaway": "Always state the task, audience, format, and constraints in your prompt.",
        "diagram_steps": ["CLEAR TASK", "FORMAT + RULES", "USEFUL OUTPUT"],
        "backdrop_motif": "a stone training pedestal with four glowing seals aligning into a straight line",
    },
    {
        "keywords": ["agent", "tool use", "autonomous"],
        "concept": "AI Agents",
        "hook_question": "What makes an AI agent different from a chatbot?",
        "misconception": "Many people think an AI agent is just a normal chatbot with a longer prompt.",
        "definition": "An AI agent is a system that plans steps, uses tools, checks the results, and adjusts until it reaches a goal.",
        "metaphor": "an apprentice who does not just answer questions, but plans the drill, swings the sword, inspects the cut, and corrects his stance",
        "example": "Ask an agent to plan a trip to Berlin, and it checks train times, compares prices, builds an itinerary, and asks before booking.",
        "takeaway": "Give AI agents clear goals, limited tool access, and a human check before important actions.",
        "diagram_steps": ["PLAN STEPS", "USE TOOLS", "CHECK & ADAPT"],
        "backdrop_motif": "a circular tactical map with glowing nodes connecting planning, tools, and verification",
    },
    {
        "keywords": ["embedding", "vector", "semantic"],
        "concept": "Embeddings",
        "hook_question": "How does AI search by meaning instead of keywords?",
        "misconception": "People think AI search only matches exact keywords in a document.",
        "definition": "Embeddings turn text into lists of numbers so an AI can find passages with similar meaning, even when the words differ.",
        "metaphor": "arranging scrolls on a map by topic rather than by the first letter of their title",
        "example": "Searching for 'how to save money' also finds a paragraph titled 'student budgeting tips', because their meanings sit close together.",
        "takeaway": "Embeddings are what allow RAG systems to find relevant ideas instead of exact words.",
        "diagram_steps": ["TEXT TO VECTORS", "MAP MEANING", "MATCH IDEAS"],
        "backdrop_motif": "constellations of glowing points connected by thin crimson threads in dark space",
    },
    {
        "keywords": ["temperature", "randomness", "creative"],
        "concept": "Temperature",
        "hook_question": "Does a higher temperature make an AI smarter?",
        "misconception": "Beginners think raising the temperature setting makes the AI smarter.",
        "definition": "Temperature controls how predictable or varied an AI model's word choices are when it generates text.",
        "metaphor": "how strictly a student sticks to the textbook versus improvising during a sparring match",
        "example": "Use temperature 0 for consistent code and JSON, and a higher temperature like 0.9 to brainstorm varied story ideas.",
        "takeaway": "Keep temperature low for facts and code; raise it only for creative brainstorming.",
        "diagram_steps": ["LOW: PRECISE", "MID: BALANCED", "HIGH: CREATIVE"],
        "backdrop_motif": "a balanced scale of glowing blue order and crimson creative sparks in a dark hall",
    },
    {
        "keywords": ["fine-tun", "finetun", "train"],
        "concept": "Fine-Tuning",
        "hook_question": "Should you fine-tune an AI to teach it new facts?",
        "misconception": "People think fine-tuning is the best way to teach an AI fresh facts and dates.",
        "definition": "Fine-tuning trains an existing model on curated examples to shape its style, format, or behavior.",
        "metaphor": "repeating one sword form a thousand times until it becomes instinct, rather than memorizing an encyclopedia",
        "example": "A support team fine-tunes a model on past tickets so every reply automatically matches their calm, concise brand voice.",
        "takeaway": "Use RAG for fresh facts, and fine-tuning for consistent tone and behavior.",
        "diagram_steps": ["BASE MODEL", "EXAMPLE DRILLS", "NEW INSTINCT"],
        "backdrop_motif": "rows of glowing practice dummies in a misty dojo under moonlight",
    },
    {
        "keywords": ["neural", "deep learning", "machine learning", "how does ai learn"],
        "concept": "Neural Networks",
        "hook_question": "How does an AI actually learn from examples?",
        "misconception": "Beginners imagine a tiny human brain or a rulebook inside the computer.",
        "definition": "A neural network is layers of simple math units that adjust their connections through repeated practice on examples.",
        "metaphor": "years of daily training where thousands of tiny posture corrections slowly build instinct",
        "example": "Show a network thousands of cat photos, and it gradually strengthens the connections that recognize ears, whiskers, and fur patterns.",
        "takeaway": "AI learns patterns from examples and adjustments, not from hand-written rules.",
        "diagram_steps": ["INPUT SIGNAL", "LAYER ADJUSTMENTS", "PATTERN LEARNED"],
        "backdrop_motif": "layered geometric light nodes pulsing softly in a dark training chamber",
    },
]

GENERIC_AI_ENTRY: dict[str, object] = {
    "keywords": [],
    "concept": "AI Fundamentals",
        "hook_question": "How does this AI concept actually work?",
    "misconception": "Many beginners treat AI like magic instead of a system built from data and prediction.",
    "definition": "Modern AI learns statistical patterns from data to predict useful outputs for new inputs.",
    "metaphor": "an apprentice who practices thousands of repetitions until patterns become instinct",
    "example": "When you ask an AI to summarize lecture notes, it predicts the clearest summary based on patterns learned during training.",
    "takeaway": "Give clear inputs, check important outputs, and treat AI as a tool you direct.",
    "diagram_steps": ["CLEAR INPUT", "PATTERN MATCH", "CHECK OUTPUT"],
    "backdrop_motif": "a calm dark dojo with floating geometric light seals and drifting crimson embers",
}
