from src.checks import check, copying, name_new_combination, name_not_in_article, notice, number_not_in_article

ARTICLE = ("Police in Leeds said Anna Smith, 33, was hurt on Monday. Twenty-five people saw the crash. John Brown paid £1,200. "
           "He came third. “We are safe,” said Al-Rashid's brother.")


def test_numbers():
    assert number_not_in_article("Anna, 33, and 25 people paid 1200 pounds for the 3rd time.", ARTICLE) == []
    assert number_not_in_article("She is 34 and paid £1,300.", ARTICLE) == [34, 1300]


def test_names():
    assert name_not_in_article("The victim was Anna Smith of Leeds. Then Al-Rashid left.", ARTICLE) == []
    assert name_not_in_article("The victim was Anna Jones of Leeds.", ARTICLE) == ["Jones"]


def test_first_word_of_a_sentence_is_not_a_name():
    assert name_not_in_article("Officers came. Later: Nobody left.", ARTICLE) == []


def test_new_combination_of_known_words():
    assert name_new_combination("The bill of Anna Brown was paid.", ARTICLE) == ["Anna Brown"]
    assert name_new_combination("The bill of John Brown was paid.", ARTICLE) == []
    assert name_new_combination("Here is Leeds' Anna and Leeds's John.", ARTICLE) == []


def test_notice():
    assert notice("Click here for all the latest news.") and not notice("Anna clicked here and there.")


def test_an_extract_of_the_article_has_no_flag():
    assert check("Police in Leeds said Anna Smith, 33, was hurt on Monday. Twenty-five people saw the crash.", ARTICLE) == {}


def test_copying():
    c = copying("Anna Smith, 33, was hurt on Monday. A man named Brown paid.", ARTICLE)
    assert c["sentences"] == 2 and c["copied_sentences"] == 1 and c["longest_copy"] == 7
    assert c["copied_words"] == 7 and c["words"] == 12 and c["novel_2grams"] == 4      # one pair crosses the two sentences
