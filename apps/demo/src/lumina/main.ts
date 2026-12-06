import { createDemo } from '../shared/demo';
const demo = createDemo({ title: 'Showcase', subtitle: 'Coming together…' });
demo.start(() => demo.renderer.render(demo.scene, demo.camera));
