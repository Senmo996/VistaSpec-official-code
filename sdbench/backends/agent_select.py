"""Turn-aware drafter context with visually retrieved turns (method design, multimodal turn selection).

The turn-aware drafter context keeps the system prompt, the K most recent complete turns and the current
turn. This backend additionally keeps the past turn(s) whose observation image is most similar to the
current image: when the agent returns to a visually similar state, its earlier reply there is a useful
source for the drafter. The retrieval key is the observation image, so the selection is driven by the
multimodal history rather than by position alone; a text key (word overlap of the user observation text)
is available as a control. Only the drafter's attention mask changes, so decoding stays lossless. It
inherits the visual-history rectifier, which may be combined with the selection.

draft_turn_select = {"recent": K, "retrieve": "visual" | "text", "count": number of retrieved turns}
"""
from .agent_rectifier import AgentRectifierBackend
from .hivis import turn_keep_mask, turn_segments


def image_vector(path):
    import numpy as np
    from PIL import Image
    img = Image.open(path).convert('L').resize((32, 32), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def text_overlap(a, b):
    x, y = set(a.split()), set(b.split())
    return len(x & y) / max(1, len(x | y))


def user_turns(request):
    """(text, image path) of every user message, in order; the last one is the current turn."""
    turns = []
    for m in request['messages']:
        if m['role'] != 'user':
            continue
        if isinstance(m['content'], str):
            turns.append((m['content'], None))
            continue
        text = ' '.join(b.get('text', '') for b in m['content'] if b.get('type') == 'text')
        image = next((b.get('path') for b in m['content'] if b.get('type') == 'image'), None)
        turns.append((text, image))
    return turns


def retrieve_turns(turns, recent, key, count):
    """Indices of past turns, outside the K most recent, most similar to the current turn."""
    past, (cur_text, cur_image) = turns[:-1], turns[-1]
    candidates = list(range(max(0, len(past) - recent)))
    if not candidates or count <= 0:
        return []
    if key == 'visual':
        if cur_image is None:
            return []
        import numpy as np
        cur = image_vector(cur_image)
        score = {j: -float(np.abs(image_vector(past[j][1]) - cur).mean()) for j in candidates if past[j][1] is not None}
    else:
        score = {j: text_overlap(past[j][0], cur_text) for j in candidates}
    return sorted(score, key=lambda j: (-score[j], -j))[:count]


def select_keep_mask(ids, recent, extra_turns):
    """Turn-aware keep mask plus whole past turns (user and following assistant segment) at `extra_turns`."""
    keep = turn_keep_mask(ids, observations=recent, replies=recent)
    segments = turn_segments(ids)
    users = [i for i, (role, _, _) in enumerate(segments) if role == 'user'][:-1]
    for j in extra_turns:
        if j >= len(users):
            continue
        u = users[j]
        span = [u] + ([u + 1] if u + 1 < len(segments) and segments[u + 1][0] == 'assistant' else [])
        for i in span:
            _, s, e = segments[i]
            keep[s:e] = [True] * (e - s)
    return keep


class AgentSelectBackend(AgentRectifierBackend):
    def __init__(self, config):
        spec = config.get('draft_turn_select')
        if spec is None or set(spec) != {'recent', 'retrieve', 'count'} or spec['retrieve'] not in ('visual', 'text') \
                or type(spec['recent']) is not int or type(spec['count']) is not int or spec['recent'] < 0 or spec['count'] < 0:
            raise ValueError('draft_turn_select must be {recent: int, retrieve: visual|text, count: int}')
        if config.get('draft_turn_policy') is not None:
            raise ValueError('draft_turn_select replaces draft_turn_policy')
        base = {k: v for k, v in config.items() if k != 'draft_turn_select'}
        # Installs the drafter attention mask; the keep mask itself is computed per request below.
        base['draft_turn_policy'] = {'observations': spec['recent'], 'replies': spec['recent']}
        super().__init__(base)
        self.config['draft_turn_select'] = spec
        self._extra_turns = []

    def _generate(self, request, start):
        spec = self.config['draft_turn_select']
        self._extra_turns = retrieve_turns(user_turns(request), spec['recent'], spec['retrieve'], spec['count'])
        response, cycles = super()._generate(request, start)
        response['metadata']['execution']['draft_turn_select'] = dict(spec, retrieved_turns=list(self._extra_turns))
        return response, cycles

    def _draft_tree(self, state, first):
        if not first:
            return super()._draft_tree(state, first)
        ids = state['input_ids']
        draft_ids = self.utils.prune_image_tokens(ids, state['embeds'], state['hidden'],
            text_position_ids=self.torch.arange(ids.shape[1], device=ids.device)[None], image_token_id=151655)[0]
        keep = select_keep_mask(draft_ids[0].tolist(), self.config['draft_turn_select']['recent'], self._extra_turns)
        self.draft.turn_keep = self.torch.tensor(keep, dtype=self.torch.bool, device=self.device)
        self.draft.turn_bias = None
        state['draft_turn_visible'] = dict(prompt=len(keep), visible=sum(keep))
        policy = self.config['draft_turn_policy']
        self.config['draft_turn_policy'] = None  # keep the mask set above instead of the parent's recency-only mask
        try:
            return super()._draft_tree(state, first)
        finally:
            self.config['draft_turn_policy'] = policy
