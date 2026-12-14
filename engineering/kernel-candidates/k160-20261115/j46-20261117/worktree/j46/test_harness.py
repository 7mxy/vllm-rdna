"""Full HTTP/lifecycle/collector CPU audit. No inference requests or GPU imports."""
import copy
import ast
import __future__
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import pickle
import types
import unittest
from unittest.mock import patch, Mock

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE / "runtime-site"))
import request_case as c
import fresh_process as fresh
import window
import launch_runtime
from j46_diagnostics.observer import Observer


def schema():
    return dict(paths={"/health":{"get":{}},"/metrics":{"get":{}},"/v1/models":{"get":{}},
        "/tokenize":{"post":{"requestBody":{"content":{"application/json":{"schema":{"$ref":"#/components/schemas/Tokenize"}}}}}},
        "/v1/completions":{"post":{"requestBody":{"content":{"application/json":{"schema":{"$ref":"#/components/schemas/Completion"}}}}}}},
        components={"schemas":{"Tokenize":{"properties":{"model":{},"prompt":{}}},
            "Completion":{"properties":{key:{} for key in c.COMPLETION_FIELDS}}}})


def stream(tokens=None, finish="length", done=True, usage=True):
    tokens=[10,11] if tokens is None else tokens
    rows=[dict(choices=[dict(index=0,token_ids=tokens,text="ok",finish_reason=finish,
          logprobs=dict(token_logprobs=[-.2]*len(tokens),top_logprobs=[{"ok":-.2,"x":-.4} for _ in tokens]))])]
    if usage: rows.append(dict(choices=[],usage=dict(prompt_tokens=4,completion_tokens=len(tokens))))
    raw=b"".join(b"data: "+json.dumps(row).encode()+b"\n\n" for row in rows)
    if done: raw+=b"data: [DONE]\n\n"
    return raw


def metrics(**updates):
    result=dict(running=0,waiting=0,queries=0,hits=0,external_hits=0,preemptions=0)
    result.update(updates)
    return result


def plan():
    return dict(cells=[dict(name=tag+suffix,case=tag,tokens=size,profile=p,steps=steps)
        for size,tag,steps in ((32768,"prefill32k",[40,41]),(131072,"prefill131k",[220,221]))
        for p,suffix in ((False,"-reference"),(True,"-profile"))],warmup_tokens=8192,
        cache_salts={tag:dict(warmup="a"*64,measurement="b"*64) for tag in ("prefill32k","prefill131k")})


class Tests(unittest.TestCase):
    def test_installed_salt_keys_and_chained_hashes_isolate_every_block(self):
        source=HERE / "runtime/vllm/v1/core/kv_cache_utils.py"
        tree=ast.parse(source.read_text())
        names={"generate_block_hash_extra_keys","hash_block_tokens"}
        functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
        self.assertEqual(len(functions),2)
        namespace=dict(_gen_mm_extra_hash_keys=lambda *args:([],0),_gen_lora_extra_hash_keys=lambda *args:[],
            _gen_prompt_embeds_extra_hash_keys=lambda *args:[],BlockHash=lambda value:value,NONE_HASH=b"empty")
        exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),str(source),"exec",
                     flags=__future__.annotations.compiler_flag),namespace)
        digest=lambda value:hashlib.sha256(pickle.dumps(value)).digest()
        chains=[]
        for salt in ("a"*64,"b"*64):
            request=types.SimpleNamespace(cache_salt=salt)
            parent=None;chain=[]
            for start in (0,4,8):
                extras,_=namespace["generate_block_hash_extra_keys"](request,start,start+4,0)
                self.assertEqual(extras,(("cache_salt",salt),) if start==0 else None)
                parent=namespace["hash_block_tokens"](digest,parent,[1,2,3,4],extras)
                chain.append(parent)
            chains.append(chain)
        self.assertTrue(all(a!=b for a,b in zip(*chains)))
    def test_public_schema_without_reset_is_supported(self):
        result=c.audit_schema(schema())
        self.assertFalse(result["public_cache_reset_present"])
    def test_every_missing_route_rejected(self):
        for path in schema()["paths"]:
            value=schema()
            del value["paths"][path]
            with self.subTest(path=path),self.assertRaises(ValueError): c.audit_schema(value)
    def test_wrong_http_method_rejected(self):
        value=schema();value["paths"]["/tokenize"]={"get":{}}
        with self.assertRaises(ValueError): c.audit_schema(value)
    def test_all_completion_fields_required_supported(self):
        for key in c.COMPLETION_FIELDS:
            value=schema();del value["components"]["schemas"]["Completion"]["properties"][key]
            with self.subTest(key=key),self.assertRaises(ValueError): c.audit_schema(value)
    def test_schema_anyof_and_allof(self):
        value=schema();comp=value["components"]["schemas"]
        comp["Completion"]={"allOf":[{"properties":{key:{} for key in c.COMPLETION_FIELDS if key!="cache_salt"}},
                                           {"properties":{"cache_salt":{}}}]}
        comp["Tokenize"]={"anyOf":[{"properties":{"model":{},"messages":{}}},{"properties":{"model":{},"prompt":{}}}]}
        c.audit_schema(value)
    def test_unsupported_post_never_calls_network(self):
        with patch.object(c.urllib.request,"urlopen") as network:
            with self.assertRaises(ValueError): c.post("/reset_prefix_cache")
            network.assert_not_called()
    def test_request_http_method_model_and_stream_fields(self):
        response=io.BytesIO(stream())
        with patch.object(c.urllib.request,"urlopen",return_value=response) as network:
            c.post("/v1/completions",dict(model=c.MODEL,prompt=[1,2,3,4]))
            req=network.call_args.args[0]
            self.assertEqual(req.get_method(),"POST")
            self.assertEqual(req.get_header("Content-type"),"application/json")
            self.assertEqual(json.loads(req.data)["model"],"dsv4-flash")
    def test_parse_stream_ordered_fp32_bits_and_early_eos(self):
        result=c.decode_stream(io.BytesIO(stream(finish="stop")),4,c.time.perf_counter())
        self.assertEqual(result["token_ids"],[10,11])
        self.assertEqual(result["logprob_bits"][0]["bits"],struct.pack(">f",-.2).hex())
        self.assertEqual([p[0] for p in result["logprob_bits"][0]["top"]],["ok","x"])
    def test_no_done_no_usage_no_finish_rejected(self):
        for raw in (stream(done=False),stream(usage=False),stream(finish=None)):
            with self.assertRaises(RuntimeError): c.decode_stream(io.BytesIO(raw),4,c.time.perf_counter())
    def test_wrong_usage_and_too_many_or_no_tokens(self):
        for raw,prompt in ((stream(),5),(stream(tokens=[]),4),(stream(tokens=list(range(9))),4)):
            with self.assertRaises(RuntimeError): c.decode_stream(io.BytesIO(raw),prompt,c.time.perf_counter())
    def test_error_stream_is_not_partial_success(self):
        with self.assertRaises(RuntimeError):
            c.decode_stream(io.BytesIO(b'data: {"error":"worker failed"}\n\n'),4,c.time.perf_counter())
    def test_logprob_arrays_and_invalid_token_alignment(self):
        for update in ({"token_ids":[1.5]}, {"logprobs":{"token_logprobs":[-.2],"top_logprobs":[]}},
                       {"index":1},{"logprobs":{"token_logprobs":[float("nan")]*2,"top_logprobs":[{"x":-.2}]*2}}):
            row=json.loads(stream().splitlines()[0][6:]);row["choices"][0].update(update)
            raw=b"data: "+json.dumps(row).encode()+b"\n\n"
            with self.assertRaises((ValueError,RuntimeError)): c.decode_stream(io.BytesIO(raw),4,c.time.perf_counter())
    def test_timeout_is_bounded(self):
        with patch.object(c.time,"perf_counter",return_value=801):
            with self.assertRaises(TimeoutError): c.decode_stream(io.BytesIO(stream()),4,0)
    def test_metrics_missing_ambiguous_nan_rejected(self):
        text="\n".join(f'{name}{{engine="0"}} 0' for name in c.METRICS.values())
        self.assertEqual(c.parse_metrics(text),metrics())
        for bad in ("",text+"\n"+text,text.replace(" 0"," nan",1)):
            with self.assertRaises(ValueError): c.parse_metrics(bad)
    def test_cold_proof_cannot_use_stale_metrics(self):
        with self.assertRaises(ValueError): c.cold_proof(metrics(),metrics(),{})
    def test_hits_external_hits_preemption_and_usage_rejected(self):
        for key in ("hits","external_hits","preemptions"):
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.cold_proof(metrics(),metrics(queries=4,**{key:1}),{})
        with self.assertRaises(ValueError):
            c.cold_proof(metrics(),metrics(queries=4),dict(prompt_tokens_details=dict(cached_tokens=4)))
    def test_supported_salt_and_metrics_proof(self):
        trace=[]
        def fakepost(path,body):
            trace.append("post")
            self.assertEqual(path,"/v1/completions")
            self.assertEqual(body["cache_salt"],"b"*64)
            self.assertEqual(body["model"],c.MODEL)
            self.assertEqual(body["max_tokens"],8)
            return io.BytesIO(stream())
        with patch.object(c,"idle_metrics",side_effect=lambda:(trace.append("idle") or metrics())), \
             patch.object(c,"post",side_effect=fakepost),patch.object(c,"metrics",return_value=metrics(queries=4)):
            result=c.request([1,2,3,4],cache_salt="b"*64,before_send=lambda:trace.append("arm"))
        self.assertEqual(trace,["idle","arm","post"])
        self.assertTrue(result["cache_proof"]["cold_prefix_verified"])
    def test_invalid_salts_and_api_failure_not_ignored(self):
        for salt in ("", "x/", "x"*129, None):
            with self.assertRaises(ValueError): c.request([1],cache_salt=salt)
        with patch.object(c,"idle_metrics",return_value=metrics()),patch.object(c,"post",side_effect=RuntimeError("HTTP failure")):
            with self.assertRaisesRegex(RuntimeError,"HTTP failure"): c.request([1],cache_salt="a")
    def test_strict_comparison_includes_topk_order_and_namespace(self):
        ref=dict(prompt_ids_sha256="same",token_ids=[1],logprob_bits=[{"top":[["a","1"],["b","2"]]}],text="a",cache_salt="s")
        self.assertTrue(c.compare(ref,ref)["strict_exact"])
        for key,value in (("cache_salt","other"),("token_ids",[2]),("logprob_bits",[{"top":[["b","2"],["a","1"]]}])):
            with self.assertRaises(RuntimeError): c.compare(ref,dict(ref,**{key:value}))
    def test_exact_four_cells_and_no_new_workloads(self):
        self.assertTrue(fresh.validate_plan(plan()))
        for mutate in (lambda p:p["cells"].append(p["cells"][0]),lambda p:p["cells"][0].update(tokens=200000),
                       lambda p:p.update(warmup_tokens=4096),lambda p:p["cache_salts"]["prefill32k"].update(measurement="a"*64)):
            value=plan();mutate(value)
            with self.assertRaises(ValueError): fresh.validate_plan(value)
    def test_cell_commands_do_not_change_numerical_settings(self):
        template=dict(env=dict(VLLM_SERVER_DEV_MODE="0",DSV4_HC_HEAD_DETERMINISTIC="0",TMPDIR="/tmp/private"),argv=["python","same-model"])
        first=fresh.cell_command(template,Path("/tmp/own/reference"),"ref")
        second=fresh.cell_command(template,Path("/tmp/own/profile"),"profile")
        self.assertEqual(first["argv"],second["argv"])
        for key in set(first["env"])-fresh.MUTABLE:
            self.assertEqual(first["env"][key],second["env"][key])
        self.assertNotEqual(first["env"]["J46_EVIDENCE_DIR"],second["env"]["J46_EVIDENCE_DIR"])
    def test_cell_command_rejects_development_or_api_key(self):
        for command in (dict(env=dict(VLLM_SERVER_DEV_MODE="1"),argv=[]),dict(env={},argv=["--api-key","x"])):
            with self.assertRaises(RuntimeError): fresh.cell_command(command,Path("/tmp/own"),"bad")
    def test_direct_cleanup_refuses_outside_profile_cgroup(self):
        with self.assertRaisesRegex(RuntimeError,"unsupervised"):
            fresh.peers()
    def test_harness_audit_failure_occurs_before_any_service_command(self):
        with tempfile.TemporaryDirectory() as temp:
            here=Path(temp)
            (here/"runtime-command.json").write_text('{"env":{},"argv":[]}')
            (here/"measurement-plan.json").write_text(json.dumps(plan()))
            with patch.object(window,"HERE",here),patch.object(window,"authorise",return_value={}), \
                 patch.object(window.ipc_safety,"preflight",return_value={}),patch.object(window,"atomic"), \
                 patch.object(c,"audit_server",side_effect=ValueError("unsupported endpoint")),patch.object(window.d,"run") as commands:
                with self.assertRaisesRegex(ValueError,"unsupported endpoint"): window.run(Path("unused"))
                commands.assert_not_called()
    def exercise_lifecycle(self, fail_call=None):
        import passive
        current={"cell":-1}
        servers=[];calls=[];cleanups=[]
        def spawn(*args,**kwargs):
            current["cell"]+=1
            server=types.SimpleNamespace(pid=5000+current["cell"],stdout=io.BytesIO(b"mock startup\n"))
            servers.append(server)
            return server
        def owned():
            base=100+4*current["cell"]
            return {str(base+i):dict(pid=base+i,start_ticks=1) for i in range(4)}
        def fake_request(ids,cache_salt,before_send=None):
            calls.append((current["cell"],ids[0],cache_salt))
            if fail_call==len(calls): raise RuntimeError("injected cell failure")
            if ids[0]==8192: self.assertIsNone(before_send)
            if before_send: before_send()
            return dict(prompt_ids_sha256=str(ids[0]),token_ids=[10],logprob_bits=["x"],text="x",
                        cache_salt=cache_salt,wall_s=1.,usage={},cache_proof=dict(cold_prefix_verified=True))
        d=types.SimpleNamespace(workers=types.SimpleNamespace(snapshot=lambda path,ids:dict(identities=ids),
            policy_keys=lambda:set(),validate=lambda proof,keys:proof))
        sampler=Mock();sampler.start.return_value=sampler
        realpath=Path
        def paths(value):
            return types.SimpleNamespace(iterdir=lambda:iter([])) if value=="/sys/class/kfd/kfd/proc" else realpath(value)
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            template=dict(env={},argv=["python","same-model"])
            def atomic(path,value): path.write_text(json.dumps(value))
            with patch.object(fresh,"Path",side_effect=paths),patch.object(fresh.subprocess,"Popen",side_effect=spawn), \
                 patch.object(fresh,"stop_cell",side_effect=lambda server,driver:(cleanups.append(server.pid) or {})), \
                 patch.object(passive,"workers",side_effect=owned),patch.object(passive,"Sampler",return_value=sampler), \
                 patch.object(c,"audit_server",return_value={}),patch.object(c,"idle_metrics",return_value=metrics()), \
                 patch.object(c,"prompt",side_effect=lambda size:[size]),patch.object(c,"request",side_effect=fake_request), \
                 patch("ipc_safety.inspect_live",return_value={}):
                if fail_call:
                    with self.assertRaisesRegex(RuntimeError,"injected cell failure"):
                        fresh.run(plan(),template,out,d,atomic,lambda server:None,None)
                else:
                    result=fresh.run(plan(),template,out,d,atomic,lambda server:None,None)
                    self.assertTrue(all(row["numerical"]["strict_exact"] for row in result.values()))
                    self.assertEqual(len({result[tag][mode]["fresh_process_proof"]["api_pid"] for tag in result for mode in ("reference","instrumented")}),4)
                sampler.stop.assert_called_once()
        self.assertEqual(cleanups,[server.pid for server in servers])
        return servers,calls
    def test_four_fresh_processes_identical_warmups_and_cold_namespaces(self):
        servers,calls=self.exercise_lifecycle()
        self.assertEqual(len(servers),4)
        self.assertEqual([row[1] for row in calls],[8192,32768,8192,32768,8192,131072,8192,131072])
        self.assertTrue(all(row[2]==("a"*64 if row[1]==8192 else "b"*64) for row in calls))
    def test_cell_failure_aborts_sequence_and_still_cleans_up(self):
        servers,calls=self.exercise_lifecycle(fail_call=3)
        self.assertEqual(len(servers),2)
        self.assertEqual(len(calls),3)
    def test_complete_mock_harvest_and_output_paths_without_torch(self):
        class Event:
            def __init__(self,t): self.t=t
            def synchronize(self): pass
            def elapsed_time(self,other): return other.t-self.t
        class Array:
            def __init__(self,values,ptr): self.values,self.ptr=values,ptr
            def detach(self): return self
            def cpu(self): return self
            def tolist(self): return copy.deepcopy(self.values)
            def numel(self): return len(self.values)
            def data_ptr(self): return self.ptr
            def __getitem__(self,item): return Array(self.values[item],self.ptr)
        def tensor(shape,size,address,stride):
            return types.SimpleNamespace(shape=shape,element_size=lambda:size,data_ptr=lambda:address,stride=lambda i:stride)
        cuda=types.SimpleNamespace(memory_allocated=lambda:0,memory_reserved=lambda:0,max_memory_allocated=lambda:0)
        with tempfile.TemporaryDirectory() as temp:
            obs=Observer(types.SimpleNamespace(cuda=cuda),temp)
            obs.case,obs.step="prefill32k",40
            obs.events=[dict(name=f"attention.forward:model.layers.{layer}",start=Event(layer*10+1),stop=Event(layer*10+3),
                stream=7,host_enqueue_ms=0,layer=layer,prefix=f"model.layers.{layer}",call_changed_stream=False) for layer in range(43)]
            for layer in (2,3,42):
                flat,ptr=Array([0,3,8,11,999,-999],1000+layer),Array([0,2,4],2000+layer)
                obs.csrs.append((layer,flat,ptr,16))
                obs.sparse_inputs[layer]=dict(indices_ptr=flat.data_ptr(),indptr_ptr=ptr.data_ptr(),num_kv=16,heads=4,kv_row_bytes=1024)
                for offset,cachebase,length,count in ((0,2**34+layer*100000,4,None),(8,2**36+layer*100000,6,4)):
                    table=Array([[0,1]],4000)
                    obs.gathers.append((layer,dict(out=tensor((1,16,512),2,9000,8192),k_cache=tensor((4,2336),1,cachebase,2336),
                        seq_lens=Array([length],3000),gather_lens=Array([count],3001) if count is not None else None,
                        block_table=table,block_size=4,offset=offset,table_original_base=4000,table_original_stride0=8)))
            obs.harvest(Event(0),Event(1000),(7,7))
            records=list(Path(temp).glob("prefill32k-step40-pid*.json"))
            self.assertEqual(len(records),1)
            result=json.loads(records[0].read_text())
            self.assertEqual(len(result["observed_attention_layer_prefixes"]),43)
            self.assertEqual({v["layer"] for v in result["coverage"]},{2,3,42})
            for row in result["coverage"]:
                self.assertEqual(row["statistics"]["total_consumed_CSR_entries"],4)
                self.assertEqual(row["statistics"]["unused_capacity_entries"],2)
                self.assertTrue(row["statistics"]["complete_prefix"])
                self.assertEqual((Path(temp)/row["csr_file"]).stat().st_size,16)
        self.assertNotIn("torch",sys.modules)


    def test_compare_json_reloaded_reference_regression(self):
        # Forward-06 false trip: reused reference loaded from JSON (lists) vs fresh tuples.
        import request_case as c
        fresh=dict(prompt_ids_sha256="ab",token_ids=[1,2],text=" x",cache_salt="s",
                   logprob_bits=[dict(bits="bfe2fb64",top=[(" anchor","bfe2fb64"),(" signal","bff2fb64")])])
        reloaded=json.loads(json.dumps(fresh))
        self.assertIsInstance(reloaded["logprob_bits"][0]["top"][0],list)
        self.assertTrue(c.compare(reloaded,fresh)["strict_exact"])
        self.assertTrue(c.compare(fresh,reloaded)["strict_exact"])
        flipped=json.loads(json.dumps(fresh));flipped["logprob_bits"][0]["top"][1][1]="bff2fb65"
        with self.assertRaises(RuntimeError): c.compare(flipped,fresh)
        reordered=json.loads(json.dumps(fresh));reordered["logprob_bits"][0]["top"].reverse()
        with self.assertRaises(RuntimeError): c.compare(reordered,fresh)

if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    paths=[HERE/name for name in ("request_case.py","fresh_process.py","window.py","launch_runtime.py","analyse_attempt.py","test_harness.py")]
    (ROOT/"harness-validation.json").write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,
        errors=len(result.errors),failures=len(result.failures),torch_imported="torch" in sys.modules,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
