"""Isolated disarmed SIH mode-request experiment. No arm, motor, trajectory or hardware interface."""
import hashlib, importlib.util, json, os, pathlib, re, resource, selectors, signal, subprocess, sys, time
R=pathlib.Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01")
C=R/".dual_ai_runtime/rl_campaign"; S=R/".dual_ai_runtime/service"
REG=C/"px4_stock_sih_motion_observer_170_registration_UNUSED.json"
T=C/"owner_runs/px4_stock_sih_motion_observer_170_UNUSED"
OLD=C/"verifiers/owner_px4_sih138_disarmed_dds_first_rx_20261128.py"
FIX=C/"verifiers/owner_px4_138_149_scoped_artifact_qualification_20261129.py"
OLDREG=C/"px4_sih138_disarmed_dds_first_rx_registration_20261128.json"
PRE=C/"px4_138_149_scoped_artifact_registration_20261129.json"
J=S/"jobs/job-5bcfb0a9f29cd032f869ae25357735b1b674537e82e0788b7114930f32cb85bf"
P=J/"candidate/scripts/landing/px4_stock_sih_capture_window_v1.py"
O="r3-integration-20261129-2319"
LIMITS={"runs":1,"px4_launches":1,"agent_launches":1,"observer_launches":1,"physics_cap":8192,"wall_seconds":50,"inside_seconds":45,"identity_wait_seconds":3,"identity_wait_scans":150,"observer_wall_seconds":16,"spin_calls":2400,"samples_per_topic":2048,"minimum_per_required":2,"native_queries":96,"query_timeout_seconds":1,"query_output_bytes":4096,"log_bytes_per_process":262144,"artifact_bytes":8388608,"file_bytes":16777216,"application_tx":25,"heartbeat_cap":24,"mode_request_cap":1,"policy":0,"training":0,"hardware":0}
def need(v,msg):
    if not v: raise RuntimeError(msg)
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def rd(p): return json.loads(pathlib.Path(p).read_text())
def mod(p,name):
    spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def ns():return {k:os.readlink("/proc/self/ns/"+k) for k in ("net","pid","time")}
def authority(r):
    l=rd(S/"foreground_lease.json"); c=rd(C/"control.json")
    need(l["owner"]==O==r["owner"] and time.time()<min(l["expires_at"],r["deadline_unix"]) and not (S/"active_phase.json").exists(),"authority")
    need(c["mode"]=="active" and c["accepted_base_sha"]==r["research_base"] and c["current_job_id"]==r["candidate_job"],"control")
    need(all(rd(p)["state"] in {"ACCEPTED","BLOCKED","REPLAN","CANCELED","CANCELLED","FAILED"} for p in (S/"jobs").glob("*/status.json")),"active jobs")
    st=rd(J/"status.json");need(st["state"]=="ACCEPTED" and st["candidate_commit"]==r["candidate_commit"] and st["candidate_tree"]==r["candidate_tree"],"candidate")
def guard(r):
    authority(r);need(r["limits"]==LIMITS,"limits")
    for p,h in r["pins"].items():need(sha(p)==h,"pin "+p)
    review=rd(C/"px4_stock_sih_readiness_heartbeat_155_project_review.json")
    need(review["candidate_commit"]==r["candidate_commit"] and review["independent_software_pass"],"independent candidate check")
    prior=rd(C/"px4_138_152_native_watermark_project_review_20261129.json")
    need(prior["application_tx"]==0 and prior["runs_remaining"]==0,"sealed V3 negative control")
    need(rd(C/"px4_sih_readiness_heartbeat_155_native_review_20261129.json")["passed"] is True,"native precondition")
    old=mod(OLD,"old138")
    need(old.identity()==rd(OLDREG)["identity"],"original native identity drift")
    need(old.LIMITS["physics_cap"]==LIMITS["physics_cap"],"physics cap")
    return old
def save(path,obj,cap=8388608):
    b=(json.dumps(obj,sort_keys=True,allow_nan=False)+"\n").encode();need(len(b)<=cap,"artifact bytes")
    with path.open("xb") as f:f.write(b);f.flush();os.fsync(f.fileno())
    return {"path":str(path),"bytes":len(b),"sha256":sha(path)}
prior = mod(C/"verifiers/owner_px4_138_152_native_watermark_20261129.py","passive_owner")
stat_identity, snapshot, role_exes = prior.stat_identity, prior.snapshot, prior.role_exes
native_entries, classify = prior.native_entries, prior.classify
def anchors_from_owner(old):
    doc=rd(T/"owner_anchors.json")
    need(doc["owner_pid"]==os.getppid() and doc["namespace"]==ns(),"owner binding")
    anchors=doc["anchors"];need(set(anchors)=={"px4","agent"},"anchor roles")
    need(len({x["pid"] for x in anchors.values()})==2,"anchor distinctness")
    exes=role_exes(old)
    for role,x in anchors.items():
        need(x["parent"]==doc["owner_pid"] and x["exe"]==exes[role],"anchor parent/exe")
        need(x["argv"]==doc["argv"][role],"anchor argv")
        need(snapshot(x["pid"])==x,"anchor live mismatch")
    return anchors
def prime_complete(rows):
    """Require 1.9 seconds of priming with 100--250 ms gaps in both clocks."""
    return len(rows)>=2 and rows[-1]["begin_ns"]-rows[0]["begin_ns"]>=1900000000 and rows[-1]["stamp"]-rows[0]["stamp"]>=1900000 and all(100000000<=b["begin_ns"]-a["begin_ns"]<=250000000 and 100000<=b["stamp"]-a["stamp"]<=250000 for a,b in zip(rows,rows[1:]))
def observer(r):
    authority(r); old=mod(OLD,"old138");need(os.getpid()!=1 and ns()["net"]!=r["host_net"] and ns()["pid"]!=r["host_pid"],"child isolation")
    need(os.environ.get("HOME")==str(T) and os.environ.get("RMW_IMPLEMENTATION")=="rmw_fastrtps_cpp","ROS environment")
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    from px4_msgs.msg import VehicleStatus, OffboardControlMode, VehicleCommand, TrajectorySetpoint
    from scripts.landing.px4_stock_sih_motion_live_port_v1 import continue_from_owner
    need(VehicleStatus.ARMING_STATE_DISARMED==1,"status enum")
    m=mod(P,"candidate152_native")
    ctx=Context(); node=ex=None;out={};errors=[];queries=[];spins=0;identity_reads=0;scans=0;ids={};clients=[];ctx_initialized=False
    start=time.monotonic_ns();deadline=time.monotonic()+LIMITS["observer_wall_seconds"]+3
    def bound():need(time.monotonic()<deadline and time.time()<r["deadline_unix"],"observer deadline")
    def identity():
        nonlocal identity_reads
        bound();identity_reads+=1;fresh=anchors_from_owner(old);need(fresh==ids,"identity drift");return classify(native_entries(old),fresh,role_exes(old),set(rd(OLDREG)["identity"]["aliases"]),ns(),clients)
    def query():
        bound();need(len(queries)<LIMITS["native_queries"],"query budget")
        alias=T/"bin/px4-system_time";need(alias.is_symlink() and alias.resolve()==old.B.resolve(),"native alias")
        rec={"begin_ns":time.monotonic_ns(),"alias":str(alias),"scope":"PX4_NATIVE_HRT"};queries.append(rec)
        q=subprocess.run([str(alias),"get_hrt"],cwd=T/"work",env={"PATH":str(T/"bin")+":/usr/bin:/bin","HOME":str(T),"LC_ALL":"C"},stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=1)
        rec["end_ns"]=time.monotonic_ns();need(q.returncode==0 and len(q.stdout)<=4096,"query result")
        raw=re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]","",q.stdout.decode("utf8","replace"));a=re.findall(r"RL_NATIVE_HRT_V1 hrt_us=(\d+)\b",raw)
        need(len(a)==1 and int(a[0])>0,"native HRT reply");rec.update(sample_us=int(a[0]),raw=raw);return rec
    def spin():
        nonlocal spins
        bound();need(spins<LIMITS["spin_calls"],"spin cap");spins+=1
        ex.spin_once(timeout_sec=.03);bound()
    journal=[]; observations=[]; spent={"heartbeats":0,"mode_requests":0}; adapter=pub=control_pub=ref_pub=None; last_rows={}; epoch="156-live"; tx=[]; acks=[]; final_state={}; stop_reason="pending";motion={"native_qualified":False,"attempted_sends":[],"successful_sends":[],"application_tx":0,"first_failure":"continuation_not_reached"}
    try:
        until=time.monotonic()+3
        while True:
            bound();need(scans<150 and time.monotonic()<until,"identity wait");scans+=1
            if (T/"owner_anchors.json").is_file():
                ids=anchors_from_owner(old);identity();break
            time.sleep(.02)
        ctx.init(args=[],domain_id=37);ctx_initialized=True
        node=rclpy.create_node("rl_disarmed_mode_156",context=ctx,enable_rosout=False,start_parameter_services=False)
        ex=SingleThreadedExecutor(context=ctx);ex.add_node(node)
        qos=QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT,durability=DurabilityPolicy.VOLATILE)
        need(all(x.topic_name=="/parameter_events" for x in node.publishers),"unexpected application publisher")
        typed=mod(P.with_name("px4_stock_sih_typed_evidence_v1.py"),"typed154")
        adapter=m._adapter_class()(node,epoch=epoch,process_identity=ids,max_samples_per_topic=2048,monotonic_ns=time.monotonic_ns,qos=qos)
        adapter.start()
        topic="/fmu/in/offboard_control_mode"
        pub=node.create_publisher(OffboardControlMode,topic,10)
        control_pub=node.create_publisher(VehicleCommand,"/fmu/in/vehicle_command",10)
        ref_pub=node.create_publisher(TrajectorySetpoint,"/fmu/in/trajectory_setpoint",10)
        cursors={key:0 for key in m._TOPICS}
        graph=None
        last_attempt=0
        def collect():
            """Consume each recorded callback once, retaining the latest native sample per topic."""
            nonlocal cursors
            data=adapter.incremental_snapshot(cursors);cursors=data["cursors"]
            acks.extend(data["records"]["ack"])
            for key,values in data["records"].items():
                if values:last_rows[key]=values[-1]
            data["records"]={key:([last_rows[key]] if key in last_rows else []) for key in m._TOPICS}
            return data
        observer_namespace=ns()
        def live_guard():
            """Confirm the lease, deadline, private namespaces, and owner identities."""
            bound();authority(r)
            need(ns()==observer_namespace and observer_namespace["net"]!=r["host_net"] and observer_namespace["pid"]!=r["host_pid"],"observer namespace drift")
            need(identity()==ids,"owner identity drift")
            return True
        first_tick=None
        while True:
            bound();spin()
            if graph is None:
                if not adapter.refresh_graph():continue
                graph=adapter.graph_metadata()
            data=collect()
            if not all(k in last_rows for k in m._REQUIRED):continue
            status=last_rows["status"]["fields"];mode=last_rows["mode"]["fields"]
            need(type(status.get("arming_state")) is int and status["arming_state"]==1 and mode.get("flag_armed") is False and mode.get("flag_control_termination_enabled") is False and status.get("failsafe") is False,"unsafe state")
            now=time.monotonic_ns()
            if tx:
                cmd=tx[0]; seen=typed.correlate_ack(tx,acks)
                s_after=status["timestamp"]>cmd["native_hi_us"] and last_rows["status"]["receipt_ns"]>cmd["send_end_ns"]
                m_after=mode["timestamp"]>cmd["native_hi_us"] and last_rows["mode"]["receipt_ns"]>cmd["send_end_ns"]
                final_state={"status":last_rows["status"],"mode":last_rows["mode"],"ack":seen}
                if seen["matched"] and s_after and m_after and status["nav_state"]==VehicleStatus.NAVIGATION_STATE_OFFBOARD and mode["flag_control_offboard_enabled"] is True:
                    protocol=rd(C/"px4_stock_sih_motion_trial_158_protocol.json")
                    motion=continue_from_owner(journal=journal,spent=spent,mode_tx=tx,previous_heartbeat=journal[-1],spin=spin,collect=collect,identity=identity,query=query,ack_records=acks,expected_epoch=epoch,expected_identity=ids,expected_graph=graph,guard=live_guard,refresh_graph=adapter.refresh_graph,graph_metadata=adapter.graph_metadata,monotonic_ns=time.monotonic_ns,freshness=r["freshness"],caps=protocol["proposed_runner_caps"],gate=protocol["gate"],response=protocol["response"],publishers={"heartbeat":pub,"arm":control_pub,"reference":ref_pub},message_types={"heartbeat":OffboardControlMode,"arm":VehicleCommand,"reference":TrajectorySetpoint},simulation_only=True)
                    stop_reason="accepted_ack_and_observed_mode";break
                if now-cmd["send_end_ns"]>2000000000:
                    stop_reason="response_window_closed";break
                if mode["flag_control_offboard_enabled"] or status["nav_state"]==VehicleStatus.NAVIGATION_STATE_OFFBOARD:continue
            if not status.get("pre_flight_checks_pass") or pub.get_subscription_count()!=1 or control_pub.get_subscription_count()!=1:continue
            if now-last_attempt<100000000:continue
            last_attempt=now
            if first_tick is None:first_tick=now
            if now-first_tick>5000000000 or len(observations)>=46 or spent["heartbeats"]>=LIMITS["heartbeat_cap"]:
                stop_reason="priming_or_observation_cap";break
            need(adapter.refresh_graph() and adapter.graph_metadata()==graph,"graph drift")
            identity_before=identity()
            before=query(); decision=time.monotonic_ns(); after=query(); identity_after=identity()
            need(adapter.refresh_graph() and adapter.graph_metadata()==graph,"graph drift after clock")
            binding={"expected_epoch":epoch,"observed_epoch":data["epoch"],"expected_identity":ids,"before_identity":identity_before,"after_identity":identity_after,"expected_graph":graph,"before_graph":data["graph"],"after_graph":adapter.graph_metadata()}
            rows={k:last_rows[k] for k in m._REQUIRED}
            verdict=typed.evaluate_readiness(rows,binding=binding,timing={"before":before,"after":after,"decision_ns":decision},limits=r["freshness"])
            observations.append({"query_index":len(queries)-2,"decision_ns":decision,"snapshot":data,"outcome":verdict})
            if not verdict["ready"]:continue
            bound();stamp=after["sample_us"];begin=time.monotonic_ns()
            if begin-after["end_ns"]>10000000:continue
            if journal:
                prior=journal[-1]
                if begin-prior["begin_ns"]>250000000 or stamp-prior["stamp"]>250000:
                    stop_reason="priming_gap";break
            msg=OffboardControlMode();msg.timestamp=stamp;msg.position=True
            spent["heartbeats"]+=1;journal.append({"stamp":stamp,"begin_ns":begin})
            pub.publish(msg);journal[-1]["end_ns"]=time.monotonic_ns()
            if tx or not prime_complete(journal):continue
            need(status["system_id"]==1 and status["component_id"]==1,"target identity")
            need(spent["mode_requests"]==0 and control_pub.get_subscription_count()==1,"command admission")
            bound();cmd=VehicleCommand();need(cmd.VEHICLE_CMD_DO_SET_MODE==176,"schema")
            cmd.timestamp=stamp;cmd.command=cmd.VEHICLE_CMD_DO_SET_MODE;cmd.param1=1.;cmd.param2=6.
            cmd.target_system=1;cmd.target_component=1;cmd.source_system=244;cmd.source_component=191;cmd.from_external=True
            send_begin=time.monotonic_ns();need(send_begin-after["end_ns"]<=10000000,"command freshness")
            spent["mode_requests"]+=1
            tx.append({"request_id":"156-disarmed-offboard","fields":{"command":176,"source_system":244,"source_component":191},"native_lo_us":stamp,"send_begin_ns":send_begin,"msg_stamp":stamp})
            control_pub.publish(cmd);tx[0]["send_end_ns"]=time.monotonic_ns()
            tx[0]["native_hi_us"]=query()["sample_us"]
        until=time.monotonic()+0.35
        while time.monotonic()<until:spin();collect()
    except Exception as e:errors.append(repr(e))
    finally:
        if node is not None and ref_pub is not None:node.destroy_publisher(ref_pub)
        if node is not None and control_pub is not None:node.destroy_publisher(control_pub)
        if adapter is not None:adapter.close()
        if node is not None and pub is not None:node.destroy_publisher(pub)
        clean=bool(node is not None and not list(node.subscriptions) and all(x.topic_name=="/parameter_events" for x in node.publishers))
        for label,call in [("executor",lambda:ex.shutdown(timeout_sec=1) if ex else True),("node",lambda:node.destroy_node() if node else True),("context",lambda:ctx.shutdown() if ctx_initialized else True)]:
            try:
                if call() is False:errors.append(label+" returned false")
            except Exception as e:errors.append(label+":"+repr(e))
    attempted_sends=motion.get("attempted_sends",[]);successful_sends=motion.get("successful_sends",[]);first_failure=motion.get("first_failure")
    result={"pass":not errors and clean,"errors":errors,"observer_pid":os.getpid(),"namespace":ns(),"identities":ids,"observed_client_aliases":clients,"identity_reads":identity_reads,"spins":spins,"queries":queries,"observations":observations,"journal":journal,"spent":spent,"cleanup_verified":clean,"application_tx":motion.get("application_tx",len(journal)+len(tx)),"command_tx":tx,"acks":acks,"final_state":final_state,"stop_reason":stop_reason,"motion":motion,"attempted_sends":attempted_sends,"successful_sends":successful_sends,"first_failure":first_failure,"native_qualified":False,"latest_fields":{k:v["fields"] for k,v in last_rows.items()},"elapsed_ns":time.monotonic_ns()-start}
    artifact=save(T/"observer.json",result);print(json.dumps({"observer_artifact":artifact,"pass":result["pass"]}),flush=True);return 0 if result["pass"] else 3
def inside(r):
    old=guard(r);top=old.topo();need(top["net"]!=r["host_net"] and top["pid"]!=r["host_pid"],"isolated topology")
    resource.setrlimit(resource.RLIMIT_FSIZE,(LIMITS["file_bytes"],LIMITS["file_bytes"]))
    work=T/"work";work.mkdir();bn=T/"bin";bn.mkdir()
    (bn/"px4").symlink_to(old.B);(bn/"px4-alias.sh").symlink_to(old.P/"bin/px4-alias.sh")
    identity=rd(OLDREG)["identity"]
    for a in identity["aliases"]:(bn/a).symlink_to(old.B)
    need((bn/"px4-system_time").resolve()==old.B.resolve(),"alias identity")
    base={"PATH":str(bn)+":/usr/bin:/bin","HOME":str(T),"LC_ALL":"C","ROS_DOMAIN_ID":"37","FASTRTPS_DEFAULT_PROFILES_FILE":str(old.PROF),"ROS_LOCALHOST_ONLY":"0","PYTHONDONTWRITEBYTECODE":"1"}
    ros=["/bin/bash","-c",'source /opt/ros/humble/setup.bash && source "$1" && export RMW_IMPLEMENTATION=rmw_fastrtps_cpp && exec /usr/bin/python3 -B "$2" observer',"bash",str(old.M/"local_setup.bash"),str(pathlib.Path(__file__).resolve())]
    specs=[("agent",[str(old.A/"bin/MicroXRCEAgent"),"udp4","-p","20235","-m","dds"],{**base,"LD_LIBRARY_PATH":str(old.A/"lib")+":/opt/ros/humble/lib"}),("observer",ros,base),("px4",[str(bn/"px4"),"-d","-w",str(work),"-s",str(old.P/"etc/init.d-posix/rcS"),str(old.P/"etc")],{**base,**identity["environment"]})]
    procs={};logs={};starts={};anchors={};expected_argv={};stops={};errors=[];reason="unknown";sel=selectors.DefaultSelector();start=time.monotonic();deadline=start+45
    cap_marker=b"RL_SIH_CAP_V1 limit=8192 attempted=8192 completed=8192"
    try:
        for name,argv,env in specs:
            p=subprocess.Popen(argv,cwd=work,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
            procs[name]=p;starts[name]={"pid":p.pid,"at_ns":time.monotonic_ns()};logs[name]=bytearray();os.set_blocking(p.stdout.fileno(),False);sel.register(p.stdout,selectors.EVENT_READ,name)
            if name in {"agent","px4"}:
                snap=snapshot(p.pid)
                need(snap["parent"]==os.getpid() and snap["argv"]==argv and snap["exe"]==role_exes(old)[name],"Popen anchor mismatch")
                anchors[name]=snap;expected_argv[name]=argv
            if name!="px4":time.sleep(.25)
        save(T/"owner_anchors.pending",{"owner_pid":os.getpid(),"namespace":ns(),"anchors":anchors,"argv":expected_argv})
        os.rename(T/"owner_anchors.pending",T/"owner_anchors.json")
        while time.monotonic()<deadline and time.time()<r["deadline_unix"]:
            for key,_ in sel.select(.05):
                name=key.data;chunk=os.read(key.fd,262145-len(logs[name]))
                if not chunk:sel.unregister(key.fileobj)
                logs[name].extend(chunk)
            if any(len(x)>262144 for x in logs.values()):reason="log_limit";break
            rc=procs["observer"].poll()
            if rc is not None and rc!=0:reason="observer_failure";break
            if procs["px4"].poll() is not None or procs["agent"].poll() is not None:reason="native_early_exit";break
            if cap_marker in logs["px4"] and rc==0:reason="cap_and_observer_done";break
        else:reason="wall_limit"
    except Exception as e:errors.append(repr(e))
    finally:
        sel.close()
        for name,p in reversed(list(procs.items())):
            try:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=.5)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=1)
                stops[name]=p.returncode
                while len(logs[name])<=262144:
                    chunk=os.read(p.stdout.fileno(),262145-len(logs[name]))
                    if not chunk:break
                    logs[name].extend(chunk)
            except (BlockingIOError,ProcessLookupError) as e:errors.append(name+":"+repr(e))
            finally:p.stdout.close()
        for name,b in logs.items():
            if len(b)>262144:errors.append(name+" log limit")
            with (T/(name+".log")).open("xb") as f:f.write(b[:262144])
        if list(native_entries(old)):errors.append("native role remains")
    obs=rd(T/"observer.json") if (T/"observer.json").is_file() else {}
    txt=logs.get("px4",b"").decode("utf8","replace")
    caps=re.findall(r"RL_SIH_CAP_V1 limit=(\d+) attempted=(\d+) completed=(\d+)",txt)
    checks={"isolated":top["pid"]==ns()["pid"],"ordered":list(starts)==["agent","observer","px4"],"cap":caps==[("8192","8192","8192")],"cleanup":set(stops)=={"agent","observer","px4"} and not errors and obs.get("cleanup_verified") is True,"observed":stops.get("observer")==0 and obs.get("pass") is True,"owner":all(obs.get("identities",{}).get(k,{}).get("pid")==starts.get(k,{}).get("pid") for k in ("agent","px4")),"bounded_send":len(obs.get("command_tx",[]))<=1 and len(obs.get("journal",[]))<=24 and obs.get("application_tx")==len(obs.get("command_tx",[]))+len(obs.get("journal",[])),"queries":len(obs.get("queries",[]))<=96,"terminal":reason=="cap_and_observer_done"}
    result={"pass":all(checks.values()),"checks":checks,"errors":errors,"reason":reason,"cap":caps,"starts":starts,"stops":stops,"observer_errors":obs.get("errors"),"observer_sha256":sha(T/"observer.json") if obs else None,"log_sha256":{n:sha(T/(n+".log")) for n in logs},"application_tx":obs.get("application_tx"),"native_admission":False}
    art=save(T/"inside.json",result);print(json.dumps({"inside_artifact":art,"pass":result["pass"]}),flush=True);return 0 if result["pass"] else 2
def main():
    r=rd(REG);mode=sys.argv[1]
    if mode=="observer":return observer(r)
    if mode=="inside":return inside(r)
    old=guard(r);need(mode=="execute" and ns()["net"]==r["host_net"] and ns()["pid"]==r["host_pid"] and time.time()+55<r["deadline_unix"],"outer admission")
    T.mkdir(mode=0o700,parents=True,exist_ok=False)
    argv=old.ns(T);argv[-1]=str(pathlib.Path(__file__).resolve());argv.append("inside")
    t=time.time();rc=None;err=None;out={}
    try:
        q=subprocess.run(argv,env={"PATH":"/usr/bin:/bin","HOME":str(T),"LC_ALL":"C"},capture_output=True,timeout=50);rc=q.returncode;err=q.stderr.decode(errors="replace")[:16384]
        need(len(q.stdout)<=262144 and len(q.stderr)<=16384,"outer output cap")
        s=json.loads(q.stdout);a=s["inside_artifact"];p=T/"inside.json";need(a["path"]==str(p) and a["bytes"]==p.stat().st_size and a["sha256"]==sha(p),"inside receipt")
        out=rd(p);need(s["pass"]==out["pass"],"summary")
    except Exception as e:err=repr(e)
    result={"goal":r["goal"],"registration_sha256":sha(REG),"start_unix":t,"end_unix":time.time(),"returncode":rc,"error":err,"inside":out,"runs_spent":1,"runs_remaining":0,"native_admission":False}
    a=save(T/"raw_report.json",result);print(json.dumps({"receipt":a,**result}),flush=True);return 0 if rc==0 and out.get("pass") is True else 2
if __name__ == "__main__": raise SystemExit("170 offline prototype: native admission denied")
