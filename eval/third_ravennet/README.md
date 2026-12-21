Model code of RAVEn / BRAVEn (github.com/ahaliassos/raven, MIT, see LICENSE_raven), vendored for eval/third_*.py.
Unchanged except: imports renamed espnet.* -> eval.third_ravennet.*, the unused asr/, utils/ and lm/ parts removed,
and two distutils version checks replaced by constants (Python 3.12). Research evaluation only; not used by the app.
