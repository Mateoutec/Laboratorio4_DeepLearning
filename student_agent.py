import re
from collections import deque

class AssemblyAgent:
    def __init__(self):
        self.system_prompt = "Deterministic planner"

    def solve(self, scenario_context: str, llm_engine_func) -> list:
        if "Attack object" in scenario_context:
            return self._solve_object_domain(scenario_context)

        if "Pick up a block" in scenario_context:
            return self._solve_blocks_domain(scenario_context)

        # Fallback mínimo con LLM si apareciera un dominio no cubierto.
        # En los dominios del laboratorio, el planner determinista resuelve directamente.
        try:
            raw = llm_engine_func(
                prompt=scenario_context + "\n\nReturn only the action sequence, one action per line.",
                system=self.system_prompt,
                max_new_tokens=256,
                temperature=0.0,
                do_sample=False,
                enable_thinking=False
            )
            return self._parse_llm_actions(raw)
        except Exception:
            return []

    def _parse_llm_actions(self, raw_text: str):
        actions = []
        for line in raw_text.splitlines():
            line = line.strip().lower()
            match = re.search(r"\(([^()]+)\)", line)
            if match:
                actions.append("(" + " ".join(match.group(1).split()) + ")")
        return actions

    def _last_statement(self, text):
        return text.split("[STATEMENT]")[-1].lower()

    def _fmt(self, action, args):
        return "(" + action + " " + " ".join(args) + ")"

    # ============================================================
    # DOMAIN 1: Attack / Feast / Succumb / Overcome
    # ============================================================
    def _parse_object_domain(self, text):
        seg = self._last_statement(text)

        init = re.search(
            r"as initial conditions i have that, (.*?)\.\s*my goal",
            seg,
            re.S
        ).group(1)

        goal = re.search(
            r"my goal is to have that (.*?)\.\s*\n",
            seg,
            re.S
        ).group(1)

        init = init.replace(" and ", ", ")
        goal = goal.replace(" and ", ", ")

        objects = sorted(set(re.findall(r"object ([a-z])", init + "," + goal)))

        facts = {
            "craves": set(),
            "province": set(),
            "planet": set(),
            "pain": set(),
            "harmony": False
        }

        for part in [p.strip() for p in init.split(",") if p.strip()]:
            m = re.search(r"object ([a-z]) craves object ([a-z])", part)
            if m:
                facts["craves"].add((m.group(1), m.group(2)))
                continue

            m = re.search(r"planet object ([a-z])", part)
            if m:
                facts["planet"].add(m.group(1))
                continue

            m = re.search(r"province object ([a-z])", part)
            if m:
                facts["province"].add(m.group(1))
                continue

            m = re.search(r"pain object ([a-z])", part)
            if m:
                facts["pain"].add(m.group(1))
                continue

            if "harmony" in part:
                facts["harmony"] = True

        goal_craves = set()
        for m in re.finditer(r"object ([a-z]) craves object ([a-z])", goal):
            goal_craves.add((m.group(1), m.group(2)))

        return objects, facts, goal_craves

    def _norm_obj(self, facts):
        return (
            tuple(sorted(facts["craves"])),
            tuple(sorted(facts["province"])),
            tuple(sorted(facts["planet"])),
            tuple(sorted(facts["pain"])),
            facts["harmony"]
        )

    def _object_goal_ok(self, state, goal_craves):
        current_craves = set(state[0])
        return goal_craves.issubset(current_craves)

    def _object_successors(self, state, objects):
        craves = set(state[0])
        province = set(state[1])
        planet = set(state[2])
        pain = set(state[3])
        harmony = state[4]

        successors = []

        def add(action, args, nf):
            successors.append((action, args, self._norm_obj(nf)))

        action_order = ["feast", "succumb", "attack", "overcome"]

        for action in action_order:

            if action == "feast":
                for x, y in sorted(craves):
                    if x in province and harmony:
                        nf = {
                            "craves": set(craves),
                            "province": set(province),
                            "planet": set(planet),
                            "pain": set(pain),
                            "harmony": harmony
                        }
                        nf["pain"].add(x)
                        nf["province"].add(y)
                        nf["craves"].discard((x, y))
                        nf["province"].discard(x)
                        nf["harmony"] = False
                        add("feast", (x, y), nf)

            elif action == "succumb":
                for x in objects:
                    if x in pain:
                        nf = {
                            "craves": set(craves),
                            "province": set(province),
                            "planet": set(planet),
                            "pain": set(pain),
                            "harmony": harmony
                        }
                        nf["province"].add(x)
                        nf["planet"].add(x)
                        nf["harmony"] = True
                        nf["pain"].discard(x)
                        add("succumb", (x,), nf)

            elif action == "attack":
                for x in objects:
                    if x in province and x in planet and harmony:
                        nf = {
                            "craves": set(craves),
                            "province": set(province),
                            "planet": set(planet),
                            "pain": set(pain),
                            "harmony": harmony
                        }
                        nf["pain"].add(x)
                        nf["province"].discard(x)
                        nf["planet"].discard(x)
                        nf["harmony"] = False
                        add("attack", (x,), nf)

            elif action == "overcome":
                for x in objects:
                    for y in objects:
                        if x != y and x in pain and y in province:
                            nf = {
                                "craves": set(craves),
                                "province": set(province),
                                "planet": set(planet),
                                "pain": set(pain),
                                "harmony": harmony
                            }
                            nf["harmony"] = True
                            nf["province"].add(x)
                            nf["province"].discard(y)
                            nf["pain"].discard(x)
                            nf["craves"].add((x, y))
                            add("overcome", (x, y), nf)

        return successors

    def _solve_object_domain(self, text):
        objects, facts, goal_craves = self._parse_object_domain(text)
        start = self._norm_obj(facts)

        queue = deque([(start, [])])
        visited = {start}

        while queue:
            state, path = queue.popleft()

            if self._object_goal_ok(state, goal_craves):
                return [self._fmt(a, args) for a, args in path]

            if len(path) > 18:
                continue

            for action, args, next_state in self._object_successors(state, objects):
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, path + [(action, args)]))

        return []

    # ============================================================
    # DOMAIN 2: Blocks / mount_node
    # ============================================================
    def _parse_blocks_domain(self, text):
        seg = self._last_statement(text)

        init = re.search(
            r"as initial conditions i have that, (.*?)\.\s*my goal",
            seg,
            re.S
        ).group(1)

        goal = re.search(
            r"my goal is to have that (.*?)\.\s*\n",
            seg,
            re.S
        ).group(1)

        init = init.replace(" and ", ", ")
        goal = goal.replace(" and ", ", ")

        blocks = sorted(set(re.findall(r"the ([a-z]+) block", init + "," + goal)))

        on = {b: "table" for b in blocks}

        for m in re.finditer(r"the ([a-z]+) block is on top of the ([a-z]+) block", init):
            on[m.group(1)] = m.group(2)

        for m in re.finditer(r"the ([a-z]+) block is on the table", init):
            on[m.group(1)] = "table"

        goals = set()
        for m in re.finditer(r"the ([a-z]+) block is on top of the ([a-z]+) block", goal):
            goals.add((m.group(1), m.group(2)))

        return blocks, on, goals

    def _norm_blocks(self, on, holding):
        return (tuple(sorted(on.items())), holding)

    def _clear_blocks(self, on, holding):
        clear = set()

        for block in on:
            if block == holding:
                continue

            has_something_on_top = False
            for other, support in on.items():
                if other != holding and support == block:
                    has_something_on_top = True
                    break

            if not has_something_on_top:
                clear.add(block)

        return clear

    def _blocks_goal_ok(self, state, goals):
        on = dict(state[0])
        for upper, lower in goals:
            if on.get(upper) != lower:
                return False
        return True

    def _blocks_successors(self, state, blocks):
        on = dict(state[0])
        holding = state[1]
        clear = self._clear_blocks(on, holding)

        successors = []

        def add(action, args, new_on, new_holding):
            successors.append((action, args, self._norm_blocks(new_on, new_holding)))

        action_order = ["pick", "unmount_node", "put", "mount_node"]

        for action in action_order:

            if holding is None:
                if action == "pick":
                    for x in blocks:
                        if on.get(x) == "table" and x in clear:
                            new_on = on.copy()
                            new_on[x] = "hand"
                            add("engage_payload", (x,), new_on, x)

                elif action == "unmount_node":
                    for x in blocks:
                        y = on.get(x)
                        if y not in ["table", "hand"] and x in clear:
                            new_on = on.copy()
                            new_on[x] = "hand"
                            add("unmount_node", (x, y), new_on, x)

            else:
                x = holding

                if action == "put":
                    new_on = on.copy()
                    new_on[x] = "table"
                    add("release_payload", (x,), new_on, None)

                elif action == "mount_node":
                    for y in blocks:
                        if y != x and y in clear:
                            new_on = on.copy()
                            new_on[x] = y
                            add("mount_node", (x, y), new_on, None)

        return successors

    def _solve_blocks_domain(self, text):
        blocks, on, goals = self._parse_blocks_domain(text)
        start = self._norm_blocks(on, None)

        queue = deque([(start, [])])
        visited = {start}

        while queue:
            state, path = queue.popleft()

            if self._blocks_goal_ok(state, goals):
                return [self._fmt(a, args) for a, args in path]

            if len(path) > 22:
                continue

            for action, args, next_state in self._blocks_successors(state, blocks):
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, path + [(action, args)]))

        return []
