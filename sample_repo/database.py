class User:
    def __init__(self, username, password_hash):
        self.username = username
        self.password_hash = password_hash


def get_user(username):
    """Fake DB lookup."""
    return User(username, "hashed-password")
