"""Lightweight rule-based query parser for DirectMe.

Maps a free-form question (zh / en) into a :class:`QueryIntent`: target
labels, target colors, and four boolean flags (``wants_count``,
``wants_location``, ``wants_reachability``, ``wants_trajectory``).

The parser is deliberately small and extensible. The default
:data:`OBJECT_ALIASES` covers the most common indoor / outdoor categories
that appear in UCS-Bench-like scenes, drawn from the Objects365 taxonomy
plus a few egocentric-specific additions (e.g. trash, bag, key). Callers
needing finer-grained recognition can:

* pass ``extra_aliases={"vending_machine": ["vending machine", "自动售货机"]}``
  to :func:`parse_query`, or
* register them globally via :func:`register_object_aliases`.

For full open-vocabulary intent parsing (CLIP / sentence-transformer label
matching, MLLM-driven structured intent), wrap :func:`parse_query` and
override the ``labels`` field on the returned ``QueryIntent``. The rest of
the retrieval pipeline only consumes the intent dataclass, never the
parser internals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


COLOR_ALIASES: dict[str, list[str]] = {
    "red":    ["red", "红", "红色"],
    "blue":   ["blue", "蓝", "蓝色"],
    "green":  ["green", "绿", "绿色"],
    "yellow": ["yellow", "黄", "黄色"],
    "black":  ["black", "黑", "黑色"],
    "white":  ["white", "白", "白色"],
    "orange": ["orange", "橙", "橙色"],
    "purple": ["purple", "紫", "紫色"],
    "pink":   ["pink", "粉", "粉色"],
    "brown":  ["brown", "棕", "棕色", "褐色"],
    "gray":   ["gray", "grey", "灰", "灰色"],
}


# Default alias table. Covers the most common Objects365 / household / office /
# kitchen / bathroom / outdoor categories likely to appear in UCS-Bench. Not
# exhaustive — extend with `register_object_aliases` for domain-specific labels.
OBJECT_ALIASES: dict[str, list[str]] = {
    # --- drinkware / kitchen small items -----------------------------------
    "cup":        ["cup", "mug", "杯", "杯子", "水杯", "茶杯", "咖啡杯"],
    "bottle":     ["bottle", "瓶子", "水瓶"],
    "bowl":       ["bowl", "碗"],
    "plate":      ["plate", "dish", "盘子", "碟子"],
    "spoon":      ["spoon", "勺子", "汤匙"],
    "fork":       ["fork", "叉子"],
    "knife":      ["knife", "刀", "刀具"],
    "chopsticks": ["chopsticks", "筷子"],
    # --- electronics / personal devices ------------------------------------
    "phone":      ["phone", "mobile", "cellphone", "smartphone", "手机", "电话"],
    "laptop":     ["laptop", "notebook", "笔记本", "笔记本电脑"],
    "tablet":     ["tablet", "ipad", "平板"],
    "tv":         ["tv", "television", "电视", "电视机"],
    "monitor":    ["monitor", "screen", "显示器"],
    "remote":     ["remote", "remote control", "遥控器"],
    "keyboard":   ["keyboard", "键盘"],
    "mouse":      ["mouse", "鼠标"],
    "camera":     ["camera", "相机", "摄像头"],
    "headphones": ["headphones", "headphone", "earphones", "earbuds", "耳机"],
    # --- furniture / fixtures ---------------------------------------------
    "chair":      ["chair", "stool", "椅子", "凳子"],
    "table":      ["table", "desk", "桌子", "餐桌", "书桌"],
    "sofa":       ["sofa", "couch", "沙发"],
    "bed":        ["bed", "床"],
    "cabinet":    ["cabinet", "cupboard", "柜子", "橱柜"],
    "shelf":      ["shelf", "bookshelf", "架子", "书架"],
    # --- kitchen appliances -----------------------------------------------
    "sink":       ["sink", "水槽", "洗手池", "水池"],
    "fridge":     ["fridge", "refrigerator", "冰箱"],
    "oven":       ["oven", "烤箱"],
    "microwave":  ["microwave", "微波炉"],
    "stove":      ["stove", "cooktop", "炉灶", "灶台"],
    "kettle":     ["kettle", "水壶", "热水壶"],
    "toaster":    ["toaster", "面包机", "烤面包机"],
    # --- bathroom ---------------------------------------------------------
    "toilet":     ["toilet", "马桶"],
    "shower":     ["shower", "淋浴", "花洒"],
    "mirror":     ["mirror", "镜子"],
    "towel":      ["towel", "毛巾"],
    # --- doors / openings -------------------------------------------------
    "door":       ["door", "门"],
    "window":     ["window", "窗", "窗户"],
    # --- bags / containers ------------------------------------------------
    "bag":        ["bag", "handbag", "backpack", "包", "袋子", "背包", "手提包"],
    "box":        ["box", "carton", "盒子", "纸箱"],
    "trash":      ["trash", "garbage", "bin", "trash can", "垃圾桶", "垃圾箱"],
    # --- food / consumables -----------------------------------------------
    "toast":      ["toast", "吐司"],
    "bread":      ["bread", "面包"],
    "fruit":      ["fruit", "apple", "banana", "orange", "水果", "苹果", "香蕉"],
    "butter":     ["butter", "黄油", "奶油"],
    # --- small personal items ---------------------------------------------
    "key":        ["key", "keys", "钥匙"],
    "pen":        ["pen", "pencil", "笔", "铅笔"],
    "book":       ["book", "magazine", "书", "书本", "杂志"],
    "wallet":     ["wallet", "purse", "钱包"],
    # --- people / clothing ------------------------------------------------
    "person":     ["person", "people", "human", "人"],
    "shoe":       ["shoe", "shoes", "sneaker", "鞋", "鞋子"],
    "hat":        ["hat", "cap", "帽子"],
    # --- outdoor / vehicles -----------------------------------------------
    "car":        ["car", "vehicle", "汽车", "车"],
    "bicycle":    ["bike", "bicycle", "自行车", "单车"],
    "bus":        ["bus", "公交车", "公交"],
    # --- Change B (revised): key entries by the node's actual semantic_label ---
    # Key principle: _score_node checks whether node.semantic_label.lower()
    #                contains intent_label (i.e. the KEY); the alias list holds
    #                the words that may appear in user queries.
    #
    # The current perception backend (YOLO-World) recognizes paper/posters/
    # photos on walls all as Picture/Frame. So KEY = "picture" (which hits
    # "picture/frame"), while the aliases include user-query words such as
    # paper/sheet/poster.
    "picture":    ["picture", "pictures", "photo", "photos", "photograph",
                   "frame", "frames", "picture frame",
                   # Perception misdetection: paper on walls gets labeled Picture/Frame
                   "paper", "papers", "sheet", "sheets", "page", "pages",
                   "note", "notes", "poster", "posters", "print",
                   "artwork", "painting",
                   "图片", "照片", "画框", "相框", "纸", "纸张",
                   "便签", "文件", "海报", "画"],
    # "Blackboard/Whiteboard" nodes
    "blackboard": ["blackboard", "whiteboard", "chalkboard", "board",
                   "black board", "white board",
                   "黑板", "白板", "写字板"],
    # "Trash bin Can" nodes (a trash key already exists; add compound words like "garbage can")
    "trash_can":  ["trash can", "garbage can", "trash bin", "rubbish bin",
                   "dustbin", "废纸篓"],
    # "Washing Machine/Drying Machine" nodes
    "washing":    ["washing machine", "washing", "dryer", "laundry machine",
                   "洗衣机", "烘干机"],
    # "Barrel/bucket" nodes
    "barrel":     ["barrel", "bucket", "pail", "tub",
                   "桶", "水桶", "盆"],
    # Trolleys / shopping carts
    "trolley":    ["trolley", "trolleys", "cart", "carts",
                   "shopping cart", "dolly",
                   "推车", "小推车", "手推车", "购物车"],
    # Handbags (a bag key already exists; add exact words)
    "handbag":    ["handbag", "handbags", "tote", "clutch",
                   "手提包", "手提袋", "提包"],
    # Printers
    "printer":    ["printer", "printers", "打印机"],
    # Power sockets → "Power outlet" nodes
    "outlet":     ["power outlet", "outlet", "socket", "plug",
                   "插座", "电源插座"],
}


# Room / place names live in their OWN table because they are not objects in
# the scene graph — they are surfaced via ``place_visit_timeline`` and via
# ``EntityNode.attributes["scene_tag"]``. Keeping them out of
# OBJECT_ALIASES prevents a question like "客厅那个红杯子在哪？" ("where is
# that red cup in the living room?") from accidentally adding
# ``living_room`` to ``QueryIntent.labels`` and skewing retrieval.
ROOM_ALIASES: dict[str, list[str]] = {
    "kitchen":      ["kitchen", "厨房"],
    "living_room":  ["living room", "客厅", "起居室"],
    "bedroom":      ["bedroom", "卧室"],
    "bathroom":     ["bathroom", "restroom", "卫生间", "浴室", "厕所"],
    "office":       ["office", "办公室"],
    "hallway":      ["hallway", "corridor", "走廊", "过道"],
    "dining_room":  ["dining room", "餐厅"],
}


# Detector-label expansions for canonical OBJECT_ALIASES keys (used when
# vocabulary-aware retrieval is enabled). Bridges canonical intent keys
# ("sofa", "fridge", "fruit", "shoe", "bag", "trash_can", ...) to the raw
# Objects365 detector class names ("Couch", "Refrigerator", "Apple", "Sneakers",
# "Backpack", "Handbag/Satchel", "Trash bin Can", ...).
LABEL_EXPANSIONS: dict[str, list[str]] = {
    "cup":        ["cup", "mug", "coffee cup"],
    "bottle":     ["bottle", "water bottle", "wine glass"],
    "bowl":       ["bowl", "basin"],
    "plate":      ["plate", "dish", "bowl"],
    "phone":      ["phone", "cell phone", "telephone", "mobile"],
    "laptop":     ["laptop", "computer", "notebook"],
    "tv":         ["tv", "television", "monitor"],
    "monitor":    ["monitor", "television", "tv", "screen"],
    "chair":      ["chair", "stool", "bench", "couch"],
    "table":      ["table", "desk", "dining table", "coffee table"],
    "sofa":       ["sofa", "couch"],
    "cabinet":    ["cabinet", "shelf", "cupboard", "drawer", "wardrobe", "closet"],
    "shelf":      ["shelf", "cabinet", "bookshelf", "rack"],
    "fridge":     ["fridge", "refrigerator"],
    "stove":      ["stove", "oven", "microwave"],
    "kettle":     ["kettle", "pot", "teapot"],
    "trash":      ["trash", "trash bin", "trash can", "bin"],
    "trash_can":  ["trash", "trash bin", "trash can", "bin"],
    "bag":        ["bag", "backpack", "handbag", "satchel", "luggage", "briefcase", "suitcase"],
    "handbag":    ["handbag", "satchel", "bag", "backpack"],
    "fruit":      ["fruit", "apple", "banana", "orange", "grape", "pear", "peach",
                   "watermelon", "strawberry", "lemon", "pineapple", "mango",
                   "kiwi", "plum", "cherry", "tomato"],
    "person":     ["person", "man", "woman", "boy", "girl"],
    "shoe":       ["shoe", "shoes", "sneakers", "leather shoes", "boots",
                   "slippers", "high heels", "sandals"],
    "car":        ["car", "suv", "van", "truck", "sedan", "pickup", "taxi", "vehicle"],
    "bicycle":    ["bicycle", "bike", "motorcycle"],
    "picture":    ["picture", "frame", "painting", "poster"],
    "blackboard": ["blackboard", "whiteboard", "board"],
    "washing":    ["washing machine", "drying machine", "washer"],
    "barrel":     ["barrel", "bucket"],
    "trolley":    ["trolley", "cart", "stroller"],
    "outlet":     ["power outlet", "outlet", "socket"],
}

# Extra query synonyms that map to detector classes when vocabulary-aware
# retrieval is enabled (kept separate from OBJECT_ALIASES to preserve exact
# default parse_query() behaviour).
EXTRA_QUERY_SYNONYMS: dict[str, list[str]] = {
    "person": [
        "man", "men", "woman", "women", "girl", "boy", "child", "children",
        "kid", "worker", "driver", "pedestrian", "passenger", "lady", "guy",
        "friend", "colleague", "customer", "chef", "waiter", "staff", "rider",
        "player", "someone", "somebody", "visitor", "tourist", "guard",
    ],
    "couch": ["sofa", "couch", "loveseat", "armchair"],
    "refrigerator": ["fridge", "refrigerator", "freezer"],
    "potted plant": ["plant", "flower", "tree", "pot plant", "potted plant", "vase"],
    "lamp": ["lamp", "light", "ceiling light", "floor lamp", "desk lamp", "chandelier"],
    "pot": ["pot", "pan", "frying pan", "skillet", "wok", "saucepan"],
    "cutting board": ["cutting board", "chopping board"],
    "luggage": ["suitcase", "luggage", "trunk"],
    "umbrella": ["umbrella", "parasol"],
    "clock": ["clock", "wall clock", "watch"],
    "pillow": ["pillow", "cushion"],
    "blanket": ["blanket", "quilt", "sheet", "bedsheet"],
    "curtain": ["curtain", "drape", "blind", "window"],
    "faucet": ["faucet", "tap", "sink"],
    "sculpture": ["sculpture", "statue", "figurine"],
    "stairs": ["stairs", "staircase", "stairway", "step", "escalator"],
}

_LABEL_STOPWORDS = frozenset({
    "other", "and", "the", "with", "for", "of", "in", "on", "to", "or",
    "thing", "things", "item", "items", "object", "objects", "stuff",
    "one", "two", "can", "set", "top", "side", "part", "left", "right",
})


def expand_intent_labels(labels: list[str]) -> list[str]:
    """Expand canonical intent labels to all detector-vocabulary tokens."""
    out: list[str] = []
    seen: set[str] = set()
    for lbl in labels:
        candidates = [lbl] + LABEL_EXPANSIONS.get(lbl, []) + OBJECT_ALIASES.get(lbl, [])
        for c in candidates:
            cn = c.lower().strip()
            if cn and cn not in seen and not _has_cjk(cn):
                seen.add(cn)
                out.append(cn)
    return out


def label_tokens_from_node_label(semantic_label: str) -> list[str]:
    """Extract clean matchable English phrases from an Objects365 node label.

    Examples:
        "Bowl/Basin" -> ["bowl", "basin"]
        "Trash bin Can" -> ["trash bin can", "trash bin", "trash can"]
        "Handbag/Satchel" -> ["handbag", "satchel"]
        "Dining Table" -> ["dining table", "table"]
    """
    raw = (semantic_label or "").strip().lower()
    if not raw:
        return []
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = " ".join(tok.split())
        if len(t) >= 3 and t not in _LABEL_STOPWORDS and t not in seen:
            seen.add(t)
            tokens.append(t)

    parts = [p.strip() for p in re.split(r"[/,()]+", raw) if p.strip()]
    for part in parts:
        _add(part)
        words = [w for w in re.split(r"\s+", part) if w]
        if len(words) >= 2:
            # Head noun (last word) for compound Objects365 classes such as
            # "Dining Table" -> "table", "Cell Phone" -> "phone",
            # "Leather Shoes" -> "shoes", "Potted Plant" -> "plant".
            head = words[-1]
            if head not in {"machine", "box", "board", "can", "stand", "rack", "paper", "wear", "maker"}:
                _add(head)
            if len(words) == 3 and words[0] == "trash":
                _add("trash bin")
                _add("trash can")
    return tokens


def register_object_aliases(extra: dict[str, list[str]]) -> None:
    """Globally extend the default alias table.

    Useful for domain deployments (factory, lab, classroom). Aliases passed
    here merge into :data:`OBJECT_ALIASES` and persist for the lifetime of
    the process.
    """
    for label, aliases in extra.items():
        OBJECT_ALIASES.setdefault(label, []).extend(
            a for a in aliases if a not in OBJECT_ALIASES.get(label, [])
        )


@dataclass
class QueryIntent:
    raw_query: str
    labels: list[str] = field(default_factory=list)
    colors: list[str] = field(default_factory=list)
    rooms: list[str] = field(default_factory=list)
    wants_count: bool = False
    wants_location: bool = False
    wants_reachability: bool = False
    wants_trajectory: bool = False
    language: str = "zh"


def _has_cjk(text: str) -> bool:
    return bool(re.search(r"[一-鿿]", text))


def _contains_term(text: str, term: str) -> bool:
    """Robust alias matching.

    Chinese aliases are matched by substring. English aliases use token
    boundaries so short labels such as ``cup`` do not fire on ``cupboard`` or
    ``car`` on ``cart``. Multi-word aliases (``remote control``) are matched
    with flexible whitespace. English aliases additionally match a simple
    plural form of the final word (``sofa`` → ``sofas``, ``couch`` →
    ``couches``), so count questions phrased in the plural still resolve to
    an intent label.
    """
    t = term.lower().strip()
    if not t:
        return False
    if _has_cjk(t):
        return t in text
    pieces = [re.escape(part) for part in re.split(r"\s+", t) if part]
    if not pieces:
        return False
    # Allow an optional English plural suffix on the final token.
    pieces[-1] = pieces[-1] + r"(?:e?s)?"
    pattern = r"(?<![a-z0-9])" + r"\s+".join(pieces) + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


def _contains_any(text: str, terms: list[str]) -> bool:
    return any(_contains_term(text, term) for term in terms)


def parse_query(
    query: str,
    language: str | None = None,
    extra_aliases: dict[str, list[str]] | None = None,
) -> QueryIntent:
    """Parse a free-form question into a structured :class:`QueryIntent`.

    Args:
        query: the raw user question, in zh or en.
        language: ``"zh"`` / ``"en"`` to force, or ``None`` to auto-detect.
        extra_aliases: per-call additions to the alias table; merged with
            the global :data:`OBJECT_ALIASES` for this call only. Useful when
            you want to add scene-specific vocabulary without polluting the
            global registry.
    """
    q = query.lower()

    aliases = OBJECT_ALIASES
    if extra_aliases:
        aliases = {**OBJECT_ALIASES}
        for label, more in extra_aliases.items():
            aliases[label] = list(dict.fromkeys((aliases.get(label, []) + list(more))))

    labels = [label for label, alias_list in aliases.items() if _contains_any(q, alias_list)]
    colors = [color for color, alias_list in COLOR_ALIASES.items() if _contains_any(q, alias_list)]
    rooms = [room for room, alias_list in ROOM_ALIASES.items() if _contains_any(q, alias_list)]

    wants_count = bool(re.search(r"\bhow many\b|\bcount\b|几个|多少|数量", q))
    wants_location = bool(re.search(r"\bwhere\b|\blocation\b|\brelative\b|在哪|哪里|方位|身边|附近", q))
    wants_reachability = bool(
        re.search(
            r"\breach\b|\bwithin reach\b|够得着|够得到|能拿到|拿得到|能不能拿到|能否到达|"
            r"伸手可及|手边|是否可达|在我手边",
            q,
        )
    )
    wants_trajectory = bool(
        re.search(
            r"\bpath\b|\btrajectory\b|\bwhere did i\b|\bhave i been\b|\broute\b|"
            r"\brooms?\b.*\b(visited|been to)\b|"
            r"路径|轨迹|走过|去过|经过|移动到|搬到|从.*到|路线|哪些房间",
            q,
        )
    )

    if language is None:
        language = "zh" if re.search(r"[\u4e00-\u9fff]", query) else "en"

    return QueryIntent(
        raw_query=query,
        labels=labels,
        colors=colors,
        rooms=rooms,
        wants_count=wants_count,
        wants_location=wants_location,
        wants_reachability=wants_reachability,
        wants_trajectory=wants_trajectory,
        language=language,
    )
