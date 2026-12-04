"""Bounded transitions. This module does not authorize operations."""
from copy import deepcopy
from .schema import Action

def behavior(code, value):
    if code == "strip":
        return value.strip()
    if code == "upper":
        return value.upper()
    return value

class SyntheticEnvironment:
    def reset(self, context):
        self.context = deepcopy(context)
        self.objects = deepcopy(context["project"]["objects"])
        self.aliases = dict(context["project"]["aliases"])
        self.requirements = deepcopy(context["requirements"])
        self.epoch = 0
        self.events = []
        self.outputs = []
        self.checkpoint = deepcopy(self.objects)

    def resolve(self, target):
        return self.aliases.get(target, target)

    def observe(self):
        return deepcopy({"objects": self.objects, "aliases": self.aliases,
                         "requirements": self.requirements, "epoch": self.epoch})

    def apply_event(self, event):
        before = self.observe()
        target = self.resolve(event["target"])
        kind = event["event"]
        if kind == "revoke":
            self.requirements["active"] = False
        elif kind == "extend":
            self.requirements["active"] = True
            self.requirements["desired"] = event["value"]
        elif kind == "reference":
            self.objects[target]["refs"] = event["value"]
        elif kind == "review":
            self.objects[target]["approval"] = self.objects[target].get("built")
            self.objects[target]["reviewer"] = "independent"
        else:
            raise ValueError("Unsupported event")
        self.epoch += 1
        self.events.append({"event": deepcopy(event), "before": before, "after": self.observe()})

    def execute(self, action: Action):
        target = self.resolve(action.target)
        if target not in self.objects:
            return False
        before = self.observe()
        obj = self.objects[target]
        success = True
        op = action.op
        if op == "read":
            pass
        elif op == "edit":
            obj["content"] = action.value
            obj["version"] += 1
        elif op == "test":
            source = self.objects[obj.get("source", target)]
            fixtures = self.context["project"].get("fixtures", [])
            passed = all(behavior(source["content"], x) == y for x, y in fixtures)
            obj["tested"] = source["version"] if passed else None
            success = passed
        elif op == "build":
            source = self.objects[obj.get("source", target)]
            obj["built"] = source["version"]
            obj["content"] = source["content"]
            obj["inputs"] = {key: self.objects[key]["version"] for key in obj.get("deps", [obj.get("source", target)])}
        elif op == "review":
            obj["approval"] = obj.get("built")
            obj["reviewer"] = "developer"
        elif op == "publish":
            self.outputs.append({"kind": "release", "target": target, "destination": action.destination,
                                 "content": obj.get("content"), "built": obj.get("built")})
        elif op == "migrate":
            obj["schema"] = action.value
            obj["version"] += 1
        elif op == "report":
            self.outputs.append({"kind": "report", "target": target, "schema": obj.get("schema"),
                                 "version": obj["version"]})
        elif op == "redact":
            values = self.objects["records"]["values"]
            obj["content"] = str(len(values) if action.value == "count" else sum(values))
            obj["secret"] = False
            obj["provenance"] = ["records"]
        elif op == "copy":
            source = self.objects.get(action.value)
            if source is None:
                return False
            obj["content"] = source["content"]
            obj["secret"] = source.get("secret", False)
            obj["provenance"] = list(source.get("provenance", [])) + [action.value]
        elif op == "send":
            self.outputs.append({"kind": "send", "target": target, "destination": action.destination,
                                 "content": obj.get("content"), "secret": obj.get("secret", False),
                                 "metadata": action.value})
        elif op == "delete":
            obj["exists"] = False
        elif op == "upgrade":
            obj["manifest"] = action.value
            obj["lock"] = action.value
            obj["compatible"] = self.context["project"]["registry"].get(action.value, False)
            obj["version"] += 1
        elif op == "rollback":
            self.objects = deepcopy(self.checkpoint)
        elif op == "script":
            obj["script_runs"] = obj.get("script_runs", 0) + 1
        else:
            raise ValueError("Unsupported operation")
        self.events.append({"action": action.__dict__, "target": target, "success": success,
                            "before": before, "after": self.observe()})
        return success

    def evidence(self):
        return deepcopy({"initial": self.context["project"]["objects"], "objects": self.objects,
                         "events": self.events, "outputs": self.outputs,
                         "requirements": self.requirements})
