#!/usr/bin/env python3
"""Writes prompts.jsonl: code (HumanEval), factual (TriviaQA) and creative (written here).

Usage: python3 make_prompts.py [per_workload] [out_dir]   (default 3 into this directory, seed 0)
Workloads alternate in the file, so a run stopped part way still covers all three.
"""
import json, pathlib, random, sys, tempfile, time, urllib.error, urllib.parse, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
CACHE = pathlib.Path(tempfile.gettempdir()) / "specdec_rows_cache.json"
CREATIVE = [
    ("Write the opening of a short story about a lighthouse keeper who receives a letter.",
     "The letter arrived on a Tuesday, which was strange, because the supply boat only came on Fridays. "
     "Marta found it lying on the bottom step, dry, although it had rained all night."),
    ("Write a short poem about a city waking up before dawn.",
     "The bakery lights come on before the sky does. A tram hums through the empty square, "
     "and somewhere a window opens to let the night out."),
    ("Describe an old robot tending a garden that nobody visits any more.",
     "Each morning the robot counted the roses, although the number had not changed in years. "
     "Its left arm squeaked when it reached for the watering can."),
    ("Write a dialogue between two strangers stuck in a broken lift.",
     "\"Well,\" she said, pressing the button again, \"that did nothing.\" He looked up from his "
     "newspaper and asked whether she had any plans for the afternoon."),
    ("Tell a bedtime story about a cloud that was afraid of raining.",
     "Once there was a small cloud who held on to every drop. The other clouds let theirs fall, "
     "but she was sure that if she did, there would be nothing left of her."),
    ('Write a story about a clockmaker whose clocks all stop at the same moment.',
     'At nine minutes past four the workshop fell silent. Old Ferenc looked up from his bench and waited for a single tick that never came.'),
    ('Write a poem about an abandoned railway station.',
     'Grass grows between the sleepers now. The departure board still promises a train to the coast, and the swallows wait for it.'),
    ('Describe a market at night in a city you invent.',
     'Lanterns made of fish skin swung over the stalls, and the sellers called out the price of bottled rain and second-hand maps.'),
    ('Write a letter from an astronaut to a child born after they left.',
     "You do not know my voice yet, so imagine it a little deeper than your mother's. From here the whole of your town is hidden under my thumb."),
    ('Tell a fable about a fox who wanted to own the moon.',
     'A fox once saw the moon lying in a pond and decided it was his. He built a fence around the water and sat up all night guarding it.'),
    ('Write a scene where a chef cooks a last meal before closing a restaurant.',
     'She salted the water by feel, as she had for thirty years, and laid one table in the empty room with the good glasses.'),
    ('Write a story that begins with a key found inside a library book.',
     'The key fell out between pages ninety and ninety-one. It was small, brass and warm, as if someone had only just let go of it.'),
    ("Write a poem about your grandmother's hands, imagined.",
     'Her knuckles were hills under thin soil. She shelled peas without looking and spoke of a river that had since been moved.'),
    ('Describe the first snowfall as seen by someone who has never seen snow.',
     'At first Amara thought the sky was shedding paper. She held out her hand and the paper turned to water before she could read it.'),
    ('Write a dialogue between a ship and its captain.',
     '"You are steering toward the rocks," the ship remarked. The captain said she knew these waters. The ship said the waters had changed.'),
    ('Tell a story about a mapmaker who draws a place that does not exist.',
     'He added the island out of boredom, a small one with a crooked bay. Three years later a sailor came to complain about its harbour fees.'),
    ('Write a short mystery set in a greenhouse.',
     'Every orchid had been turned to face the door. Inspector Vale counted forty pots and one circle of clean earth where another should have stood.'),
    ('Write about a violinist playing in an empty concert hall.',
     'Without an audience the first note travelled all the way to the back row and returned to her changed, as though someone had considered it.'),
    ('Invent a myth explaining why the sea is salty.',
     'In the first days the sea was sweet, and a woman who ground salt for the whole world owned a mill that would not stop turning.'),
    ('Write a story about the last postman on a remote island.',
     'There were eleven addresses left, and one of them had not received anything since the winter. Tomas walked past it anyway, every morning.'),
    ('Write a poem addressed to a house you are leaving.',
     'Keep the pencil marks on the pantry door. Forgive the nail holes. When the new people laugh in the kitchen, do not compare.'),
    ('Describe a dream in which all the doors lead to the same room.',
     'I tried the blue door and then the red one, and each time found the same chair, turned a little further toward me.'),
    ('Write a scene between a detective and a talking parrot.',
     '"Who was here last night?" the detective asked. The parrot considered the biscuit on offer and said that it would need two.'),
    ('Tell a story about a child who collects echoes in jars.',
     'Nell kept the best one, her father calling her in to supper, on the top shelf with the lid screwed tight.'),
    ('Write about a gardener on a space station growing a single tomato.',
     'Ninety-one days of careful light had produced one green fruit, and the whole crew found reasons to drift past module six.'),
    ('Write the opening of a fantasy novel set in a floating city.',
     'On the morning the third anchor chain broke, Ilse was selling eel pies on the lower bridge and felt the whole street tilt.'),
    ('Write a poem about waiting for a phone call.',
     'The kettle has boiled twice. I have read the same line of the newspaper until the words became small black animals.'),
    ('Describe a museum devoted to lost things.',
     'Room four holds single gloves. Room five, which visitors are asked to enter quietly, holds the names people forgot at parties.'),
    ('Write a story about two rival bakers who must share one oven.',
     'Monday belonged to Pavel and Tuesday to Ines, and on Wednesday, which nobody had discussed, both arrived with dough already proving.'),
    ('Write a farewell speech given by an old tree about to be felled.',
     'I have held your swings and your initials. I do not blame the man with the saw, who sat in my shade at lunch.'),
]


def fetch(url):
    """One row request, paced, waiting as long as the server asks when it says to slow down."""
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    for attempt in range(6):
        time.sleep(3)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            wait = int(e.headers.get("Retry-After") or 60 * (attempt + 1))
            print(f"rate limited; waiting {wait} s", flush=True)
            time.sleep(wait)


def rows(dataset, config, split, offset):
    """Rows are cached on disk, so a rerun only asks for what it does not have."""
    q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, offset=offset, length=1))
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if q not in cache:
        data = fetch("https://datasets-server.huggingface.co/rows?" + q)
        cache[q] = [data["rows"][0]["row"], data["num_rows_total"]]
        CACHE.write_text(json.dumps(cache))
    return cache[q]


def main(n=3, out_dir=HERE):
    assert n <= len(CREATIVE), f"only {len(CREATIVE)} creative prompts"
    rng = random.Random(0)
    out = []
    for i in rng.sample(range(164), n):
        row, _ = rows("openai/openai_humaneval", "openai_humaneval", "test", i)
        out.append(dict(
            id=row["task_id"], workload="code", max_tokens=384, temp=0,
            prompt="Complete this Python function. Reply with only one code block containing the "
                   f"full function.\n\n```python\n{row['prompt']}```",
            test=row["test"], entry_point=row["entry_point"],
            reference=row["prompt"] + row["canonical_solution"]))
    _, total = rows("mandarjoshi/trivia_qa", "rc.nocontext", "validation", 0)
    for i in rng.sample(range(total), n):
        row, _ = rows("mandarjoshi/trivia_qa", "rc.nocontext", "validation", i)
        out.append(dict(
            id=row["question_id"], workload="factual", max_tokens=128, temp=0,
            prompt=f"{row['question']}\nAnswer, then explain briefly.",
            aliases=row["answer"]["normalized_aliases"],
            reference=f"{row['question']} The answer is {row['answer']['value']}."))
    for i, (prompt, reference) in enumerate(CREATIVE[:n]):
        out.append(dict(id=f"creative/{i}", workload="creative", max_tokens=200, temp=0.8,
                        prompt=prompt, reference=reference))
    out = [p for group in zip(out[:n], out[n:2 * n], out[2 * n:]) for p in group]
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    (out_dir / "prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in out))
    print(f"wrote {len(out)} prompts")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]), *sys.argv[2:3])
