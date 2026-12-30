from .common import SequenceClassifier
def build_model(**kwargs): return SequenceClassifier("bilstm",**kwargs)
