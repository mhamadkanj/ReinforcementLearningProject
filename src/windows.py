"""Step 3: the observation window: its sizes, its positions and its moves."""

# A window is (size, x, y), counted in tenths of the image.
# (10, 0, 0) = the whole image.  (6, 4, 0) = 60% of the image, top right.
SIZES = [10, 8, 6]
ACTIONS = ["up", "down", "left", "right", "shrink", "select"]
START = (10, 0, 0)

# Every possible window, and its number in the list
WINDOWS = [(s, x, y) for s in SIZES for y in range(10 - s + 1) for x in range(10 - s + 1)]
INDEX = {w: i for i, w in enumerate(WINDOWS)}


def move(window, action):
    """Return the window after one action. It can never leave the image."""
    size, x, y = window
    if action == "up":
        y -= 1
    elif action == "down":
        y += 1
    elif action == "left":
        x -= 1
    elif action == "right":
        x += 1
    elif action == "shrink" and size > SIZES[-1]:
        size, x, y = size - 2, x + 1, y + 1      # smaller, with the same centre
    last = 10 - size                             # last position that stays inside the image
    return size, min(max(x, 0), last), min(max(y, 0), last)


def crop(image, window):
    """Cut the window out of a photo."""
    size, x, y = window
    w, h = image.size
    return image.crop((x * w // 10, y * h // 10, (x + size) * w // 10, (y + size) * h // 10))


if __name__ == "__main__":
    from PIL import Image

    from data import load_split
    from viz import plot_windows

    print("Possible windows:", len(WINDOWS))
    for w in WINDOWS:
        for a in ACTIONS:
            assert move(w, a) in INDEX, f"{w} + {a} leaves the image"
    print("OK: the window never leaves the image")

    path, window = [("start", START)], START
    for action in ["shrink", "shrink", "right", "up"]:
        window = move(window, action)
        path.append((action, window))
        print(f"  {action:7s} -> {window}")

    image = Image.open(load_split("agent")["path"][0]).convert("RGB")
    plot_windows(image, path)