"""Add the engine memlock limit without changing owned-container lifecycle."""
from contextlib import contextmanager
from functools import partial

from thorbench import containers


def docker_argv(original, image, name, store, args, entrypoint=None, env=(), cache=None, engine=False):
    generated = original(image, name, store, args, entrypoint, env, cache, engine)
    if not engine:
        return generated
    image_position = len(generated) - len(args) - 1
    if generated[:2] != ["docker", "run"] or image_position < 2 or generated[image_position:] != [image] + args:
        raise ValueError("unexpected frozen Docker launcher layout")
    if any(arg.split("=", 1)[0] == "--ulimit" for arg in generated[2:image_position]):
        raise ValueError("unexpected existing Docker ulimit")
    return generated[:2] + ["--ulimit", "memlock=-1"] + generated[2:]


@contextmanager
def extension():
    original = containers.docker_argv
    try:
        containers.docker_argv = partial(docker_argv, original)
        yield
    finally:
        containers.docker_argv = original


def main(argv=None):
    with extension():
        return containers.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
