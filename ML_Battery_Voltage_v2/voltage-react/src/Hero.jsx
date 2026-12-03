import { motion, useScroll, useTransform } from "framer-motion";
import { useRef } from "react";
import heroImg from "./assets/hero.jpg";
import heroLight from "./assets/hero-light.png";

export default function Hero() {
  const ref = useRef(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end start"] });
  const page = useScroll().scrollYProgress; // whole-page progress drives the charge bar
  const scale = useTransform(scrollYProgress, [0, 1], [1, 1.35]);
  const textY = useTransform(scrollYProgress, [0, 1], [0, -90]);
  const textOpacity = useTransform(scrollYProgress, [0, 0.65], [1, 0]);

  return (
    <header className="hero" ref={ref}>
      <motion.div className="hero-bg" style={{ scale }} aria-hidden="true">
        <div className="hero-img dark" style={{ backgroundImage: `url(${heroImg})` }} />
        <div className="hero-img light" style={{ backgroundImage: `url(${heroLight})` }} />
      </motion.div>
      <motion.div className="hero-copy" style={{ y: textY, opacity: textOpacity }}>
        <motion.h1 initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.7 }}>
          Predict a battery electrode’s voltage before you test it.
        </motion.h1>
        <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.5, duration: 0.7 }}>
          Multiple machine-learning models, trained on data from the Materials Project database help in predicting the
          average voltage for electrodes. Compare against DFT values for known materials, or test your own candidate.
        </motion.p>
        <motion.div className="hero-cta" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.9 }}>
          <a className="btn" href="#try">Try the predictor</a>
          <a className="btn ghost" href="#how">How it works</a>
        </motion.div>
      </motion.div>
      <motion.div className="charge" style={{ scaleX: page }} aria-hidden="true" />
    </header>
  );
}
