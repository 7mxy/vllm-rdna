"""Pure CPU repair of visibility settings at the actual env-i exec boundary."""
import hashlib
import re
import shlex

VALUES={"SPT_NOENV":"1","DSV4_KP_DENSE_2D":"0","DSV4_HC_HEAD_DETERMINISTIC":"0",
    "DSV4_KP_POST_CAPTURE_EMPTY_CACHE":"0","DSV4_KP_PROFILE16":"0","DSV4_KP_LEDGER16":"0",
    "DSV4_KP_CENSUS16":"0","DSV4_LP_OBSERVER":"0","DSV4_KP_PROFILE":"0","DSV4_KP_CENSUS":"0"}


def environment_command(source):
    marker="env -i \\\n"
    if source.count(marker)!=1:
        raise RuntimeError("Expected exactly one sanitized launcher environment")
    tokens=shlex.split(source[source.index(marker):].replace("\\\n"," "))
    if tokens[:2]!=["env","-i"]:
        raise RuntimeError("Unrecognised launcher env boundary")
    assignments=[]
    for index,token in enumerate(tokens[2:],2):
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*=",token):
            return assignments,tokens[index:]
        assignments.append(token)
    raise RuntimeError("Launcher executable missing")


def prepare_launcher_environment(source):
    assignments,command=environment_command(source)
    current={item.split("=",1)[0]:item.split("=",1)[1] for item in assignments}
    if current.get("DSV4_KP_MM_REGISTER")!="1":
        raise RuntimeError("Launcher does not explicitly enable the qualified register kernel")
    for name,value in VALUES.items():
        if name in current and current[name]!=value:
            raise RuntimeError("Refusing to mask an unexpected launcher setting: "+name)
    prefix="  DSV4_KP_MM_REGISTER="
    if source.count(prefix)!=1:
        raise RuntimeError("Register exec environment anchor not unique")
    additions=" ".join(name+"="+value for name,value in VALUES.items() if name not in current)
    updated=source.replace(prefix,"  "+additions+" "+prefix.strip())
    new_assignments,new_command=environment_command(updated)
    if command!=new_command:
        raise RuntimeError("Visibility repair changed executable or model arguments")
    new_map={item.split("=",1)[0]:item.split("=",1)[1] for item in new_assignments}
    if any(new_map.get(name)!=value for name,value in current.items()):
        raise RuntimeError("Visibility repair changed an existing launcher assignment")
    if any(new_map.get(name)!=value for name,value in VALUES.items()):
        raise RuntimeError("Visibility settings did not reach sanitized environment")
    return updated,dict(before_sha256=hashlib.sha256(source.encode()).hexdigest(),after_sha256=hashlib.sha256(updated.encode()).hexdigest(),
        added_assignments={name:value for name,value in VALUES.items() if name not in current},
        all_existing_assignments_preserved=True,executable_and_model_arguments_unchanged=True)
