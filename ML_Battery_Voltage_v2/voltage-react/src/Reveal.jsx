import { motion } from "framer-motion";
export default function Reveal({ children, delay = 0, as = "div", ...rest }) {
  const M = motion[as];
  return (
    <M initial={{ opacity: 0, y: 28 }} whileInView={{ opacity: 1, y: 0 }}
       viewport={{ once: true, margin: "-80px" }} transition={{ duration: 0.6, delay, ease: [0.22, 1, 0.36, 1] }} {...rest}>
      {children}
    </M>
  );
}

//Reusable component to animate elements as they enter viewing area