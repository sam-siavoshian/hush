"""Hush's own extra training on webcam recordings: small changes to a few layers of both lip-reading models, in one file beside this
one (hush/webcam_base.pt: {'main': {layer: values}, 'second': ...}). Everybody starts from it, and training on your face starts
from it too. Without the file Hush reads with the published models. HUSH_BASE_ADAPTER=off turns it off, HUSH_BASE_ADAPTER=/a/file.pt
tries another one.

A personal model remembers which start it was made from ('base'). One made from another start (every one from before this file came) gets
that start's layers back, so it reads exactly as it did (Recognizer.load_adapter)."""
import hashlib, os
import torch

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'webcam_base.pt')


def shipped():
    """The file to start from, or None."""
    p = os.environ.get('HUSH_BASE_ADAPTER') or FILE
    return p if p.lower() != 'off' and os.path.exists(p) else None


def read(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def name(path):
    """Names a start by its content: '' for the published models."""
    if not path: return ''
    with open(path, 'rb') as f: return hashlib.sha256(f.read()).hexdigest()[:16]


def tagged(sd, base):
    """A personal model that says what it was made from. Without a start the file stays as it always was."""
    return {**sd, 'base': base} if base else sd


def save_personal(sd, path):
    torch.save(tagged(sd, name(shipped())), path)
