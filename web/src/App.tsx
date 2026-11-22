import { Gallery } from './ds/Gallery'

// Placeholder shell. P0.6 replaces this with the router and moves the gallery to /__ds.
export default function App() {
  const isGallery = location.pathname === '/__ds' || new URLSearchParams(location.search).has('ds')
  if (isGallery) return <Gallery />
  return <main>RCJ Maze Sim</main>
}
