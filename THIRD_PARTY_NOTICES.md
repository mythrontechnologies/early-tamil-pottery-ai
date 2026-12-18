# Third-party notices

## Aksharamukha Python 2.3

The optional transliteration adapter uses the `aksharamukha` 2.3 Python distribution by Vinodh Rajan.
The installed PyPI wheel's METADATA identifies its license as **GNU AGPL v3.0** (including the
`License` field and Trove classifier). The official Aksharamukha Python documentation currently
describes the software as **GNU GPL v3.0**. These statements differ; this project does not resolve or
reinterpret that licensing discrepancy. The dependency is pinned to 2.3, and its distribution
metadata is the basis for the AGPL notice here. Review the package's included license and obtain
appropriate legal guidance before redistributing a combined/hosted application.

Copyright: Vinodh Rajan. Project: <https://github.com/virtualvinodh/aksharamukha-python>.
Python documentation: <https://www.aksharamukha.com/python>.
PyPI release and license metadata: <https://pypi.org/project/aksharamukha/2.3/>.

The adapter calls the documented `transliterate.process(src, tgt, txt, ...)` API using the package's
script identifiers `TamilBrahmi` and `Tamil`. It is an opt-in script conversion for complete supplied
or verified Tamil-Brahmi Unicode text; it is not OCR, transcription, a sign mapping, or translation.
