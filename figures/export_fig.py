import argparse
import mlf
from SplatFlame import SplatTexAvatars

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Export images for the method overview figure")
    parser.add_argument("--conf", type=str, required=True, help="Το ίδιο yaml με την εκπαίδευση.")
    parser.add_argument("--chkp", type=str, required=True, help="Το checkpoint (.chkp) που θα φορτωθεί.")
    parser.add_argument("--outdir", type=str, default="overview_fig", help="Φάκελος εξόδου.")
    parser.add_argument("--camera", type=int, default=8, help="camera_index της κάμερας.")
    parser.add_argument("--frame", type=int, default=0, help="Ποιο καρέ της κάμερας (σειρά στον χρόνο).")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    args = parser.parse_args()

    conf = mlf.util.conf.read_conf(args.conf)

    mlf.log.info("Initializing SplatTexAvatars...")
    trainer = SplatTexAvatars(**conf)

    mlf.log.info(f"Loading checkpoint: {args.chkp}")
    trainer.checkpoint_load(args.chkp)

    dataset = {"train": trainer.trainset,
               "val":   trainer.evalset,
               "test":  trainer.testset}[args.split]

    trainer.export_overview_figure(dataset, camera_index=args.camera,
                                   outdir=args.outdir, frame=args.frame)
    mlf.log.info("Done.")