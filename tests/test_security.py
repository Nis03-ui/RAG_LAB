from rag_lab.security import hash_password, verify_password


def test_password_hash_verifies():
    encoded = hash_password("correct horse battery staple")
    assert encoded != "correct horse battery staple"
    assert verify_password(encoded, "correct horse battery staple")
    assert not verify_password(encoded, "wrong password")
