;;; Directory Local Variables            -*- no-byte-compile: t -*-
;;; For more information see (info "(emacs) Directory Variables")

;; ty can't find a Python environment by itself when Emacs is started outside
;; of one.  The minimal direnv shell doesn't have one either.  This needs
;; `pixi install -e py315'.
((python-base-mode
  . ((eglot-workspace-configuration
      . (:ty (:configuration (:environment (:python ".pixi/envs/py315"))))))))
