class SentenceBuilder:
    def __init__(self, confidence_threshold=.65, repeat_cooldown=1.5):
        self.words=[]; self.confidence_threshold=confidence_threshold; self.repeat_cooldown=repeat_cooldown; self.last_word=None; self.last_time=0.
    @property
    def text(self): return ' '.join(self.words)
    def add(self,word,confidence,now=None,force=False):
        import time
        now=time.monotonic() if now is None else now; word=str(word).strip()
        if not word or (not force and confidence<self.confidence_threshold): return False
        if word==self.last_word and now-self.last_time<self.repeat_cooldown: return False
        self.words.append(word); self.last_word=word; self.last_time=now; return True
    def correct_last(self,word):
        word=str(word).strip()
        if self.words and word: self.words[-1]=word
    def undo(self):
        if self.words: self.words.pop()
        self.last_word=self.words[-1] if self.words else None
    def reset(self): self.words.clear(); self.last_word=None; self.last_time=0.
