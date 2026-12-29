import hashlib
SEED=12272026
def sha(data):
    return hashlib.sha256(data).hexdigest()

def sub_seed(name):
    return int(sha(f'{SEED}|{name}'.encode())[:16],16)

