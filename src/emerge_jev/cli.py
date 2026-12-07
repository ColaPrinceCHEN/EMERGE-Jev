import argparse
import json

from .io import read_json, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="EMERGE + local Jev-style decisions")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "serve", "predict", "score", "temperature"):
        p = commands.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--device", help="Explicit torch device; use CUDA_VISIBLE_DEVICES to select a physical GPU")
        if name == "fit":
            p.add_argument("--out")
            p.add_argument("--steps", type=int)
            p.add_argument("--batch-size", type=int, help="Total number of examples per optimizer step")
            p.add_argument("--resume")
            p.add_argument("--resume-on-single-gpu", action="store_true",
                           help="Resume a distributed checkpoint with one worker")
            p.add_argument("--distributed", action="store_true", help="Use the workers launched by torchrun")
        if name in ("predict", "score", "temperature"):
            p.add_argument("--input", required=True)
            p.add_argument("--out", required=name == "temperature")
        if name == "temperature":
            p.add_argument("--split", choices=("dev", "calibration"), required=True)
        if name == "serve":
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8231)
    p = commands.add_parser("validate-data")
    p.add_argument("--input", required=True)
    p = commands.add_parser("split")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p = commands.add_parser("export-data")
    p.add_argument("--trace", required=True)
    p.add_argument("--annotations")
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command in ("validate-data", "split", "export-data"):
        from .jevlocal.data import export_annotations, read_rows, split_dataset
        if args.command == "validate-data":
            rows = read_rows(args.input)
            result = {"rows": len(rows), "episodes": len({r["episode_id"] for r in rows})}
        elif args.command == "split":
            result = split_dataset(args.input, args.out, seed=args.seed)
        else:
            result = export_annotations(args.trace, args.out, args.annotations)
    elif args.command == "fit":
        from .jevlocal.trainer import TrainingConfig, fit
        config = read_json(args.config)
        if args.device:
            config.setdefault("network", {})["device"] = args.device
        for key in ("out", "steps", "batch_size", "resume"):
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
        result = fit(TrainingConfig(**config), distributed=args.distributed,
                     resume_on_single_gpu=args.resume_on_single_gpu)
        if result is None:
            return
    else:
        from .jevlocal.network import JevNetwork, NetworkConfig
        config = read_json(args.config)
        if args.device:
            config["device"] = args.device
        net = JevNetwork(NetworkConfig(**config))
        if args.command == "serve":
            from .jevlocal.server import make_server
            server = make_server(net, args.host, args.port)
            print(json.dumps({"listening": f"http://{args.host}:{server.server_port}", "protocol": net.protocol()}), flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return
        if args.command == "predict":
            from .jevlocal.schema import Decision
            result = net.predict(Decision.from_dict(read_json(args.input)))
        else:
            from .jevlocal.data import read_rows
            from .jevlocal.trainer import calibrate, evaluate_network
            rows = read_rows(args.input)
            result = (calibrate(net, rows, args.out, split=args.split) if args.command == "temperature"
                      else evaluate_network(net, rows))
        if args.command != "temperature" and args.out:
            write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))

