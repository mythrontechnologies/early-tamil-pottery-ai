import pytest

from src.epigraphy.aksharamukha import TransliterationError, convert_tamil_brahmi_to_tamil


def test_installed_aksharamukha_converts_tamil_brahmi_to_tamil_script():
    result = convert_tamil_brahmi_to_tamil("𑀓𑁂")
    assert result.source_text == "𑀓𑁂"
    assert result.output_text == "கே"
    assert (result.source_script, result.target_script) == ("TamilBrahmi", "Tamil")
    assert result.engine_version == "2.3"


@pytest.mark.parametrize("text", ["", "ka", "𑀓[UNCLEAR LETTER]", "𑀓?", "க"])
def test_adapter_rejects_empty_placeholders_latin_and_non_brahmi(text):
    with pytest.raises(TransliterationError):
        convert_tamil_brahmi_to_tamil(text)
