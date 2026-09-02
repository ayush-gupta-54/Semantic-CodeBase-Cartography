from database import get_user


def verify_password(user, password):
    return user.password_hash == f"hashed-{password}"


def authenticate(username, password):
    user = get_user(username)
    return verify_password(user, password)


def login(username, password):
    if authenticate(username, password):
        return "welcome"
    return "denied"
