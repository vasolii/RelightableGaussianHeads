import argparse
import mlf
from SplatFlame import SplatTexAvatars

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Splat Tex Avatars Verification")
    parser.add_argument("--conf", type=str, required=True, help="Path to the yaml configuration.")
    #parser.add_argument("--flops", action="store_true", default=False, help="Calculate complexity info.")
    args = parser.parse_args()

    conf = mlf.util.conf.read_conf(args.conf)
    
    mlf.log.info("Initializing SplatTexAvatars in verification mode...")
    trainer = SplatTexAvatars(**conf)

    mlf.log.info("Starting rendering loop...")
    trainer.train_()
    
    mlf.log.info("Verification complete. Check your output directory for .png and .obj files.")