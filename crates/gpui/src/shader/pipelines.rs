use crate::ShaderId;
use gpui_util::collections::FxHashMap;
use std::{
    fmt::Display,
    sync::{Arc, OnceLock},
};

/// Work that builds the pipeline of one custom shader on whatever thread runs it.
pub type ShaderPreparation = Box<dyn FnOnce() + Send>;

/// The pipelines a renderer has built for custom shaders. Each is built once, either by the first
/// frame that draws the shader or ahead of that frame by a [`ShaderPreparation`]. A shader that
/// failed to build is remembered, so it is logged once and never built again.
pub struct ShaderPipelines<P> {
    pipelines: FxHashMap<ShaderId, Arc<OnceLock<Option<P>>>>,
}

impl<P> Default for ShaderPipelines<P> {
    fn default() -> Self {
        Self {
            pipelines: FxHashMap::default(),
        }
    }
}

impl<P: Clone> ShaderPipelines<P> {
    /// The pipeline of `shader`, built now if nothing has built it yet. While another thread is
    /// building it, this waits for that thread instead of building it twice.
    pub fn get<E: Display>(
        &mut self,
        shader: ShaderId,
        build: impl FnOnce() -> Result<P, E>,
    ) -> Option<P> {
        self.pipelines
            .entry(shader)
            .or_default()
            .get_or_init(|| logged(build()))
            .clone()
    }

    /// The work that builds `shader` with `build`, or `None` when it was already asked for.
    pub fn prepare<E: Display>(
        &mut self,
        shader: ShaderId,
        build: impl FnOnce() -> Result<P, E> + Send + 'static,
    ) -> Option<ShaderPreparation>
    where
        P: Send + Sync + 'static,
    {
        if self.pipelines.contains_key(&shader) {
            return None;
        }
        let pipeline = self.pipelines.entry(shader).or_default().clone();
        Some(Box::new(move || {
            pipeline.get_or_init(|| logged(build()));
        }))
    }
}

fn logged<P, E: Display>(built: Result<P, E>) -> Option<P> {
    built.inspect_err(|error| log::error!("{error:#}")).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, thread};

    const SHADER: ShaderId = ShaderId(0);

    fn never() -> Result<u32, &'static str> {
        panic!("the shader was built twice")
    }

    #[test]
    fn a_frame_waits_for_the_thread_that_is_building_its_shader() {
        let mut pipelines = ShaderPipelines::default();
        let (started, starting) = mpsc::channel();
        let (finish, finished) = mpsc::channel::<()>();
        let work = pipelines.prepare(SHADER, move || {
            started.send(()).unwrap();
            finished.recv().unwrap();
            Ok::<_, &str>(7)
        });
        let builder = thread::spawn(work.expect("the shader is new"));
        starting.recv().unwrap();
        assert!(pipelines.prepare(SHADER, never).is_none());

        let unblock = thread::spawn(move || finish.send(()).unwrap());
        assert_eq!(pipelines.get(SHADER, never), Some(7));
        unblock.join().unwrap();
        builder.join().unwrap();
    }

    #[test]
    fn a_shader_that_failed_is_not_built_again() {
        let mut pipelines = ShaderPipelines::default();
        assert_eq!(pipelines.get(SHADER, || Err::<u32, _>("rejected")), None);
        assert_eq!(pipelines.get(SHADER, never), None);
    }

    #[test]
    fn work_that_comes_late_leaves_the_pipeline_a_frame_built() {
        let mut pipelines = ShaderPipelines::default();
        let work = pipelines.prepare(SHADER, never).expect("the shader is new");
        assert_eq!(pipelines.get(SHADER, || Ok::<_, &str>(3)), Some(3));
        work();
        assert_eq!(pipelines.get(SHADER, never), Some(3));
    }
}
