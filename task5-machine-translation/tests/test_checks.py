import pytest

from src.checks import (check, copied_english, kept_names, lost_numbers, numbers, order_agreement, sentences, wrong_terms)


def found(source, output, reference=None):
    return {k for k, v in check(source, output, reference or output).items() if v}


@pytest.mark.parametrize("source, output, flagged", [
    ("He did not come.", "Il est venu.", True),
    ("He did not come.", "Il n’est pas venu.", False),
    ("He couldn’t come.", "Il pouvait venir.", True),
    ("They left without a word.", "Ils sont partis sans un mot.", False),
    ("It is not possible.", "C'est impossible.", False),
    ("If not, I will ask.", "Sinon, je demanderai.", False),
    ("Whether or not it rains, we go.", "Qu'il pleuve ou qu'il fasse beau, on y va.", False),
])
def test_negation_lost(source, output, flagged):
    assert ("negation_lost" in found(source, output)) == flagged


def test_negation_added():
    assert "negation_added" in found("He came home.", "Il n'est pas rentré.")
    assert "negation_added" not in found("Few people came.", "Presque personne n'est venu, rien.")


def test_numbers():
    assert numbers("1,000 people and 3.5% in 2011") == ["1000", "3", "5", "2011"]
    assert numbers("1 000 personnes") == ["1000"]
    assert lost_numbers("1,000 people", "1 000 personnes") == []
    assert lost_numbers("3 people", "trois personnes") == []
    assert lost_numbers("in 2011", "en 2012") == ["2011"]


def test_names():
    assert kept_names("Ria Bacon lives in London", "Ria Bacon vit à Londres") == ["Bacon", "Ria"]
    assert "name_changed" in found("I met Ria Bacon.", "J'ai rencontré Ria Lard.", "J'ai rencontré Ria Bacon.")
    assert "handle_or_link_changed" in found("See @lunarnomad today", "Voir @nomade aujourd'hui")


def test_terms():
    assert wrong_terms("The blogger was arrested", "Le journaliste a été arrêté") == ["blogger"]
    assert wrong_terms("The blogger was arrested", "La blogueuse a été arrêtée") == []


def test_english_left():
    assert copied_english("This is one of the best days", "C'est one of the best jours")
    assert not copied_english("He reads The New York Times", "Il lit The New York Times")


def test_sentences_and_length():
    assert sentences("One. Two! Three?") == 3
    assert {"sentence_missing"} <= found("He came home late that night. Nobody saw him.", "Il est rentré tard ce soir-là.")


def test_order():
    assert order_agreement("a b c d e f", "a b c d e f") == 1
    assert order_agreement("f e d c b a", "a b c d e f") == -1
    assert order_agreement("a b", "a b") is None


def test_a_good_translation_has_no_flag():
    s = "In 2011, the blogger did not leave Egypt."
    assert found(s, "En 2011, le blogueur n'a pas quitté l'Égypte.") == set()


def test_dropped_characters():
    assert "characters_dropped" in found("The hall of São José", "La mairie de So José")
    assert "characters_dropped" in found("See @maha today", "Voir maha aujourd'hui")
    assert "characters_dropped" not in found("See @maha in São Paulo", "Voir @maha à São Paulo")
    assert "characters_dropped" not in found("The city of Bogotá", "La ville de Bogota")
    assert "name_changed" not in found("Episode 1", "Épisode 1", "Episode 1")


def test_groups_of_the_explanation():
    from src.explain import RUNAWAY, SPECIAL
    assert not SPECIAL.search("a plain sentence with i and é") and SPECIAL.search("são") and SPECIAL.search("@maha")
    assert RUNAWAY.search("Horaires " + "00." * 14) and not RUNAWAY.search("Il est très, très content... vraiment !!!")
