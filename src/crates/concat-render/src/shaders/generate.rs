// SPDX-License-Identifier: AGPL-3.0-or-later

//! Translates every package's stitched shader into Rust, for the CPU.
//!
//! `cargo test -p concat-render translate_shaders -- --ignored` rewrites
//! `gen.rs` from the catalogue. Each function of each module becomes a
//! function; identical ones (the shared library) are written once.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};

use concat_effects::Catalogue;
use naga::{
    BinaryOperator as Bin, Expression as E, Handle, MathFunction as M, ScalarKind as K,
    Statement as S, TypeInner as T,
};

fn hash_of(text: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

#[derive(Default)]
struct Out {
    structs: BTreeMap<String, String>,
    functions: BTreeMap<String, String>,
}

struct Module<'a> {
    module: &'a naga::Module,
    info: &'a naga::valid::ModuleInfo,
    names: HashMap<Handle<naga::Function>, String>,
    stage_pictures: Vec<String>,
}

fn scalar_type(kind: K) -> &'static str {
    match kind {
        K::Float | K::AbstractFloat => "f32",
        K::Sint | K::AbstractInt => "i32",
        K::Uint => "u32",
        K::Bool => "bool",
    }
}

impl Module<'_> {
    fn type_name(&self, inner: &T, out: &mut Out) -> Result<String, String> {
        Ok(match inner {
            T::Scalar(s) => scalar_type(s.kind).into(),
            T::Vector { size, scalar } => {
                format!("[{}; {}]", scalar_type(scalar.kind), *size as u8)
            }
            T::Matrix {
                columns,
                rows,
                scalar,
            } => format!(
                "[[{}; {}]; {}]",
                scalar_type(scalar.kind),
                *rows as u8,
                *columns as u8
            ),
            T::Array { base, size, .. } => {
                let count = match size {
                    naga::ArraySize::Constant(n) => n.get(),
                    _ => return Err("a sized array".into()),
                };
                let base = self.type_name(&self.module.types[*base].inner, out)?;
                format!("[{base}; {count}]")
            }
            T::Struct { members, .. } => {
                let mut body = String::new();
                for (i, member) in members.iter().enumerate() {
                    let ty = self.type_name(&self.module.types[member.ty].inner, out)?;
                    let _ = writeln!(body, "    f{i}: {ty},");
                }
                let name = format!("S{:016x}", hash_of(&body));
                out.structs.insert(name.clone(), body);
                name
            }
            other => return Err(format!("type {other:?}")),
        })
    }
}

struct Function<'a, 'm> {
    m: &'a Module<'m>,
    f: &'a naga::Function,
    info: &'a naga::valid::FunctionInfo,
    declared: Vec<String>,
    /// The labels `break` and `continue` leave, innermost last.
    breaks: Vec<String>,
    continues: Vec<String>,
    labels: u32,
}

impl Function<'_, '_> {
    fn inner(&self, h: Handle<naga::Expression>) -> &T {
        self.info[h].ty.inner_with(&self.m.module.types)
    }

    fn constant(&self, h: Handle<naga::Expression>, out: &mut Out) -> Result<String, String> {
        let arena = &self.m.module.global_expressions;
        self.global_value(&arena[h], out)
    }

    fn global_value(&self, e: &naga::Expression, out: &mut Out) -> Result<String, String> {
        Ok(match e {
            E::Literal(l) => literal(*l)?,
            E::Constant(c) => self.constant(self.m.module.constants[*c].init, out)?,
            E::ZeroValue(_) => "Default::default()".into(),
            E::Splat { size, value } => {
                let v = self.constant(*value, out)?;
                format!("[{v}; {}]", *size as u8)
            }
            E::Compose { ty, components } => {
                let inner = self.m.module.types[*ty].inner.clone();
                let mut parts = Vec::new();
                for c in components {
                    let value = self.constant(*c, out)?;
                    let width = match &self.m.module.global_expressions[*c] {
                        E::Compose { ty, .. } | E::ZeroValue(ty) => {
                            match self.m.module.types[*ty].inner {
                                T::Vector { size, .. } => Some(size as u8),
                                _ => None,
                            }
                        }
                        E::Splat { size, .. } => Some(*size as u8),
                        _ => None,
                    };
                    match (&inner, width) {
                        (T::Vector { .. }, Some(n)) => {
                            for i in 0..n {
                                parts.push(format!("({value})[{i}]"));
                            }
                        }
                        _ => parts.push(value),
                    }
                }
                self.compose(&inner, parts, out)?
            }
            E::Unary {
                op: naga::UnaryOperator::Negate,
                expr,
            } => format!("-({})", self.constant(*expr, out)?),
            other => return Err(format!("constant {other:?}")),
        })
    }

    fn compose(&self, inner: &T, parts: Vec<String>, out: &mut Out) -> Result<String, String> {
        Ok(match inner {
            T::Struct { .. } => {
                let name = self.m.type_name(inner, out)?;
                let fields: Vec<String> = parts
                    .iter()
                    .enumerate()
                    .map(|(i, p)| format!("f{i}: {p}"))
                    .collect();
                format!("{name} {{ {} }}", fields.join(", "))
            }
            _ => format!("[{}]", parts.join(", ")),
        })
    }

    /// A variable's starting value, written out whole: it is read where
    /// the variable is declared, before anything has been computed.
    fn initial(&self, h: Handle<naga::Expression>, out: &mut Out) -> Result<String, String> {
        Ok(match &self.f.expressions[h] {
            E::Literal(l) => literal(*l)?,
            E::Constant(c) => self.constant(self.m.module.constants[*c].init, out)?,
            E::ZeroValue(_) => "Default::default()".into(),
            E::Splat { size, value } => {
                format!("[{}; {}]", self.initial(*value, out)?, *size as u8)
            }
            E::Compose { ty, components } => {
                let inner = self.m.module.types[*ty].inner.clone();
                let mut parts = Vec::new();
                for c in components {
                    let v = self.initial(*c, out)?;
                    match (&inner, self.inner(*c)) {
                        (T::Vector { .. }, T::Vector { size, .. }) => {
                            for i in 0..*size as u8 {
                                parts.push(format!("({v})[{i}]"));
                            }
                        }
                        _ => parts.push(v),
                    }
                }
                self.compose(&inner, parts, out)?
            }
            E::Unary {
                op: naga::UnaryOperator::Negate,
                expr,
            } => format!("-({})", self.initial(*expr, out)?),
            other => return Err(format!("a starting value {other:?}")),
        })
    }

    /// An expression as a value where it is used.
    fn value(&self, h: Handle<naga::Expression>, out: &mut Out) -> Result<String, String> {
        Ok(match &self.f.expressions[h] {
            E::Literal(l) => literal(*l)?,
            E::Constant(c) => self.constant(self.m.module.constants[*c].init, out)?,
            E::ZeroValue(_) => "Default::default()".into(),
            E::FunctionArgument(i) => format!("a{i}"),
            _ => format!("e{}", h.index()),
        })
    }

    /// Component `i` of a value that may be a scalar.
    fn part(&self, h: Handle<naga::Expression>, i: &str, out: &mut Out) -> Result<String, String> {
        let v = self.value(h, out)?;
        Ok(match self.inner(h) {
            T::Vector { .. } => format!("({v})[{i}]"),
            _ => v,
        })
    }

    /// A pointer as a Rust place, or as a uniform's `(is_frame, offset)`.
    fn place(&self, h: Handle<naga::Expression>, out: &mut Out) -> Result<Place, String> {
        Ok(match &self.f.expressions[h] {
            E::LocalVariable(l) => Place::Local(format!("l{}", l.index())),
            E::GlobalVariable(g) => {
                let global = &self.m.module.global_variables[*g];
                match global.space {
                    naga::AddressSpace::Uniform => {
                        let name = global.name.as_deref().unwrap_or("");
                        Place::Uniform {
                            buffer: if name == "frame" { "frame" } else { "params" },
                            offset: "0".into(),
                            ty: global.ty,
                        }
                    }
                    other => return Err(format!("a global in {other:?}")),
                }
            }
            E::AccessIndex { base, index } => {
                let base_place = self.place(*base, out)?;
                self.member(base_place, *base, Ok(*index), out)?
            }
            E::Access { base, index } => {
                let base_place = self.place(*base, out)?;
                let at = self.value(*index, out)?;
                self.member(base_place, *base, Err(at), out)?
            }
            other => return Err(format!("a place {other:?}")),
        })
    }

    fn member(
        &self,
        base: Place,
        base_expr: Handle<naga::Expression>,
        index: Result<u32, String>,
        _out: &mut Out,
    ) -> Result<Place, String> {
        match base {
            Place::Local(path) => {
                let pointee = match self.inner(base_expr) {
                    T::Pointer { base, .. } => self.m.module.types[*base].inner.clone(),
                    other => other.clone(),
                };
                Ok(Place::Local(match (&pointee, index) {
                    (T::Struct { .. }, Ok(i)) => format!("{path}.f{i}"),
                    (T::ValuePointer { .. }, Ok(i)) => format!("{path}[{i}]"),
                    (_, Ok(i)) => format!("{path}[{i}]"),
                    (_, Err(at)) => format!("{path}[({at}) as usize]"),
                }))
            }
            Place::Uniform { buffer, offset, ty } => {
                let types = &self.m.module.types;
                Ok(match (&types[ty].inner, index) {
                    (T::Struct { members, .. }, Ok(i)) => Place::Uniform {
                        buffer,
                        offset: format!("{offset} + {}", members[i as usize].offset),
                        ty: members[i as usize].ty,
                    },
                    (T::Array { base, stride, .. }, index) => {
                        let at = match index {
                            Ok(i) => i.to_string(),
                            Err(at) => format!("({at}) as usize"),
                        };
                        Place::Uniform {
                            buffer,
                            offset: format!("{offset} + {at} * {stride}"),
                            ty: *base,
                        }
                    }
                    (T::Vector { scalar, .. }, index) => {
                        let at = match index {
                            Ok(i) => i.to_string(),
                            Err(at) => format!("({at}) as usize"),
                        };
                        Place::UniformScalar {
                            buffer,
                            offset: format!("{offset} + {at} * 4"),
                            kind: scalar.kind,
                        }
                    }
                    (other, _) => return Err(format!("into a uniform {other:?}")),
                })
            }
            Place::UniformScalar { .. } => Err("into a scalar".into()),
        }
    }

    fn load(&self, place: Place) -> Result<String, String> {
        Ok(match place {
            Place::Local(path) => path,
            Place::UniformScalar {
                buffer,
                offset,
                kind,
            } => scalar_at(buffer, &offset, kind),
            Place::Uniform { buffer, offset, ty } => self.load_type(buffer, &offset, ty)?,
        })
    }

    fn load_type(
        &self,
        buffer: &str,
        offset: &str,
        ty: Handle<naga::Type>,
    ) -> Result<String, String> {
        Ok(match &self.m.module.types[ty].inner {
            T::Scalar(s) => scalar_at(buffer, offset, s.kind),
            T::Vector { size, scalar } => {
                let parts: Vec<String> = (0..*size as u8)
                    .map(|i| scalar_at(buffer, &format!("{offset} + {}", i * 4), scalar.kind))
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            T::Matrix {
                columns,
                rows,
                scalar,
            } => {
                let stride = if *rows as u8 == 2 { 8 } else { 16 };
                let columns: Vec<String> = (0..*columns as u8)
                    .map(|c| {
                        let parts: Vec<String> = (0..*rows as u8)
                            .map(|r| {
                                let at = format!("{offset} + {}", c * stride + r * 4);
                                scalar_at(buffer, &at, scalar.kind)
                            })
                            .collect();
                        format!("[{}]", parts.join(", "))
                    })
                    .collect();
                format!("[{}]", columns.join(", "))
            }
            T::Array { base, size, stride } => {
                let count = match size {
                    naga::ArraySize::Constant(n) => n.get(),
                    _ => return Err("an unsized uniform array".into()),
                };
                let mut parts = Vec::new();
                for i in 0..count {
                    parts.push(self.load_type(
                        buffer,
                        &format!("{offset} + {}", i * stride),
                        *base,
                    )?);
                }
                format!("[{}]", parts.join(", "))
            }
            other => return Err(format!("loading a uniform {other:?}")),
        })
    }

    fn picture(&self, h: Handle<naga::Expression>) -> Result<Option<usize>, String> {
        let E::GlobalVariable(g) = &self.f.expressions[h] else {
            return Err("a texture passed about".into());
        };
        let name = self.m.module.global_variables[*g]
            .name
            .clone()
            .unwrap_or_default();
        Ok(match name.as_str() {
            "source" | "from_texture" => Some(0),
            "to_texture" => Some(1),
            "lut_texture" | "reveal_texture" => None,
            other => {
                let target = other.trim_end_matches("_picture");
                let at = self
                    .m
                    .stage_pictures
                    .iter()
                    .position(|t| t == target)
                    .ok_or_else(|| format!("unknown texture {other}"))?;
                Some(2 + at)
            }
        })
    }

    /// Whether an expression is a pointer or a handle, never held in a `let`.
    fn is_place(&self, h: Handle<naga::Expression>) -> bool {
        matches!(
            self.inner(h),
            T::Pointer { .. } | T::ValuePointer { .. } | T::Image { .. } | T::Sampler { .. }
        )
    }

    fn assign(
        &mut self,
        h: Handle<naga::Expression>,
        code: String,
        out: &mut Out,
    ) -> Result<String, String> {
        let ty = self.m.type_name(&self.inner(h).clone(), out)?;
        self.declared.push(format!(
            "    let mut e{}: {ty} = Default::default();",
            h.index()
        ));
        Ok(format!("e{} = {code};\n", h.index()))
    }

    fn emit(&mut self, h: Handle<naga::Expression>, out: &mut Out) -> Result<String, String> {
        if self.is_place(h) {
            return Ok(String::new());
        }
        let expression = self.f.expressions[h].clone();
        let code = match expression {
            E::Literal(_) | E::Constant(_) | E::ZeroValue(_) | E::FunctionArgument(_) => {
                return Ok(String::new());
            }
            E::Load { pointer } => {
                let place = self.place(pointer, out)?;
                self.load(place)?
            }
            E::Compose { ty, components } => {
                let inner = self.m.module.types[ty].inner.clone();
                let mut parts = Vec::new();
                for c in components {
                    let v = self.value(c, out)?;
                    match (&inner, self.inner(c)) {
                        (T::Vector { .. }, T::Vector { size, .. }) => {
                            for i in 0..*size as u8 {
                                parts.push(format!("({v})[{i}]"));
                            }
                        }
                        _ => parts.push(v),
                    }
                }
                self.compose(&inner, parts, out)?
            }
            E::Splat { size, value } => {
                format!("[{}; {}]", self.value(value, out)?, size as u8)
            }
            E::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let v = self.value(vector, out)?;
                let parts: Vec<String> = (0..size as usize)
                    .map(|i| format!("({v})[{}]", pattern[i].index()))
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            E::AccessIndex { base, index } => {
                let v = self.value(base, out)?;
                match self.inner(base) {
                    T::Struct { .. } => format!("({v}).f{index}"),
                    _ => format!("({v})[{index}]"),
                }
            }
            E::Access { base, index } => {
                let v = self.value(base, out)?;
                let at = self.value(index, out)?;
                let len = match self.inner(base) {
                    T::Vector { size, .. } => *size as u32,
                    T::Matrix { columns, .. } => *columns as u32,
                    T::Array {
                        size: naga::ArraySize::Constant(n),
                        ..
                    } => n.get(),
                    _ => return Err("indexing".into()),
                };
                format!("({v})[(({at}) as usize).min({})]", len - 1)
            }
            E::ImageSample {
                image, coordinate, ..
            } => {
                let uv = self.value(coordinate, out)?;
                match self.picture(image)? {
                    Some(at) => format!("ctx.pictures[{at}].sample({uv})"),
                    None => "[0.0; 4]".into(),
                }
            }
            E::ImageLoad {
                image, coordinate, ..
            } => {
                let at = self.value(coordinate, out)?;
                match self.picture(image)? {
                    Some(slot) => format!("ctx.pictures[{slot}].load({at})"),
                    None => "[0.0; 4]".into(),
                }
            }
            E::ImageQuery { image, .. } => match self.picture(image)? {
                Some(at) => format!("ctx.pictures[{at}].dimensions()"),
                None => "[1, 1]".into(),
            },
            E::Unary { op, expr } => {
                let kind = kind_of(self.inner(h))?;
                let one = |x: String| match op {
                    naga::UnaryOperator::Negate if kind == K::Sint => {
                        format!("({x}).wrapping_neg()")
                    }
                    naga::UnaryOperator::Negate => format!("-({x})"),
                    naga::UnaryOperator::LogicalNot | naga::UnaryOperator::BitwiseNot => {
                        format!("!({x})")
                    }
                };
                match self.inner(h) {
                    T::Vector { .. } => {
                        let x = self.part(expr, "i", out)?;
                        format!("std::array::from_fn(|i| {})", one(x))
                    }
                    T::Matrix { .. } => return Err("negating a matrix".into()),
                    _ => one(self.value(expr, out)?),
                }
            }
            E::Binary { op, left, right } => self.binary(h, op, left, right, out)?,
            E::Select {
                condition,
                accept,
                reject,
            } => match (self.inner(condition), self.inner(h)) {
                (T::Vector { .. }, _) => {
                    let c = self.part(condition, "i", out)?;
                    let a = self.part(accept, "i", out)?;
                    let r = self.part(reject, "i", out)?;
                    format!("std::array::from_fn(|i| if {c} {{ {a} }} else {{ {r} }})")
                }
                _ => format!(
                    "if {} {{ {} }} else {{ {} }}",
                    self.value(condition, out)?,
                    self.value(accept, out)?,
                    self.value(reject, out)?
                ),
            },
            E::Relational { fun, argument } => {
                let v = self.value(argument, out)?;
                match fun {
                    naga::RelationalFunction::All => format!("({v}).iter().all(|b| *b)"),
                    naga::RelationalFunction::Any => format!("({v}).iter().any(|b| *b)"),
                    naga::RelationalFunction::IsNan => format!("({v}).is_nan()"),
                    naga::RelationalFunction::IsInf => format!("({v}).is_infinite()"),
                }
            }
            E::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3: _,
            } => self.math(h, fun, arg, arg1, arg2, out)?,
            E::As {
                expr,
                kind,
                convert,
            } => {
                let from = kind_of(self.inner(expr))?;
                let cast = |x: String| cast(x, from, kind, convert.is_some());
                match self.inner(h) {
                    T::Vector { .. } => {
                        let x = self.part(expr, "i", out)?;
                        format!("std::array::from_fn(|i| {})", cast(x))
                    }
                    T::Matrix { .. } => return Err("casting a matrix".into()),
                    _ => cast(self.value(expr, out)?),
                }
            }
            // Bound by the statement that calls.
            E::CallResult(_) => return Ok(String::new()),
            E::Derivative { .. } => "Default::default()".into(),
            other => return Err(format!("expression {other:?}")),
        };
        self.assign(h, code, out)
    }

    fn binary(
        &self,
        h: Handle<naga::Expression>,
        op: Bin,
        left: Handle<naga::Expression>,
        right: Handle<naga::Expression>,
        out: &mut Out,
    ) -> Result<String, String> {
        let (l, r) = (self.inner(left).clone(), self.inner(right).clone());
        // Matrix products.
        if op == Bin::Multiply {
            let a = self.value(left, out)?;
            let b = self.value(right, out)?;
            match (&l, &r) {
                (T::Matrix { columns, rows, .. }, T::Vector { .. }) => {
                    let terms: Vec<String> = (0..*columns as u8)
                        .map(|c| format!("({a})[{c}][i] * ({b})[{c}]"))
                        .collect();
                    let _ = rows;
                    return Ok(format!("std::array::from_fn(|i| {})", terms.join(" + ")));
                }
                (T::Vector { .. }, T::Matrix { rows, .. }) => {
                    let terms: Vec<String> = (0..*rows as u8)
                        .map(|r| format!("({a})[{r}] * ({b})[i][{r}]"))
                        .collect();
                    return Ok(format!("std::array::from_fn(|i| {})", terms.join(" + ")));
                }
                (T::Matrix { columns, .. }, T::Matrix { .. }) => {
                    let terms: Vec<String> = (0..*columns as u8)
                        .map(|k| format!("({a})[{k}][r] * ({b})[c][{k}]"))
                        .collect();
                    return Ok(format!(
                        "std::array::from_fn(|c| std::array::from_fn(|r| {}))",
                        terms.join(" + ")
                    ));
                }
                (T::Matrix { .. }, T::Scalar(_)) => {
                    return Ok(format!(
                        "std::array::from_fn(|c| std::array::from_fn(|r| ({a})[c][r] * ({b})))"
                    ));
                }
                (T::Scalar(_), T::Matrix { .. }) => {
                    return Ok(format!(
                        "std::array::from_fn(|c| std::array::from_fn(|r| ({a}) * ({b})[c][r]))"
                    ));
                }
                _ => {}
            }
        }
        if matches!(l, T::Matrix { .. }) {
            let a = self.value(left, out)?;
            let b = self.value(right, out)?;
            let sign = match op {
                Bin::Add => "+",
                Bin::Subtract => "-",
                _ => return Err("a matrix operator".into()),
            };
            return Ok(format!(
                "std::array::from_fn(|c| std::array::from_fn(|r| ({a})[c][r] {sign} ({b})[c][r]))"
            ));
        }
        let kind = kind_of(&l)?;
        let one = |a: String, b: String| operator(op, kind, a, b);
        Ok(match self.inner(h) {
            T::Vector { .. } => {
                let a = self.part(left, "i", out)?;
                let b = self.part(right, "i", out)?;
                format!("std::array::from_fn(|i| {})", one(a, b)?)
            }
            _ => one(self.value(left, out)?, self.value(right, out)?)?,
        })
    }

    fn math(
        &self,
        h: Handle<naga::Expression>,
        fun: M,
        arg: Handle<naga::Expression>,
        arg1: Option<Handle<naga::Expression>>,
        arg2: Option<Handle<naga::Expression>>,
        out: &mut Out,
    ) -> Result<String, String> {
        let kind = kind_of(self.inner(arg))?;
        let a = self.value(arg, out)?;
        let b = match arg1 {
            Some(x) => self.value(x, out)?,
            None => String::new(),
        };
        let width = match self.inner(arg) {
            T::Vector { size, .. } => Some(*size as u8),
            _ => None,
        };
        // The ones that fold a vector.
        let dot = |x: &str, y: &str, n: u8| {
            (0..n)
                .map(|i| format!("({x})[{i}] * ({y})[{i}]"))
                .collect::<Vec<_>>()
                .join(" + ")
        };
        match (fun, width) {
            (M::Dot, Some(n)) => return Ok(dot(&a, &b, n)),
            (M::Length, Some(n)) => return Ok(format!("({}).sqrt()", dot(&a, &a, n))),
            (M::Length, None) => return Ok(format!("({a}).abs()")),
            (M::Distance, Some(n)) => {
                let d = format!("std::array::from_fn::<f32, {n}, _>(|i| ({a})[i] - ({b})[i])");
                return Ok(format!("{{ let d = {d}; ({}).sqrt() }}", dot("d", "d", n)));
            }
            (M::Distance, None) => return Ok(format!("(({a}) - ({b})).abs()")),
            (M::Normalize, Some(n)) => {
                return Ok(format!(
                    "{{ let n = ({}).sqrt(); std::array::from_fn(|i| ({a})[i] / n) }}",
                    dot(&a, &a, n)
                ));
            }
            (M::Cross, _) => {
                return Ok(format!(
                    "[({a})[1] * ({b})[2] - ({a})[2] * ({b})[1], ({a})[2] * ({b})[0] - ({a})[0] * ({b})[2], ({a})[0] * ({b})[1] - ({a})[1] * ({b})[0]]"
                ));
            }
            (M::Reflect, Some(n)) => {
                return Ok(format!(
                    "{{ let d = {}; std::array::from_fn(|i| ({a})[i] - 2.0 * d * ({b})[i]) }}",
                    dot(&b, &a, n)
                ));
            }
            _ => {}
        }
        let vector = matches!(self.inner(h), T::Vector { .. });
        let part = |x: Option<Handle<naga::Expression>>, out: &mut Out| -> Result<String, String> {
            match x {
                Some(x) if vector => self.part(x, "i", out),
                Some(x) => self.value(x, out),
                None => Ok(String::new()),
            }
        };
        let x = part(Some(arg), out)?;
        let y = part(arg1, out)?;
        let z = part(arg2, out)?;
        let code = match (fun, kind) {
            (M::Abs, K::Sint) => format!("({x}).wrapping_abs()"),
            (M::Abs, K::Uint) => x,
            (M::Abs, _) => format!("({x}).abs()"),
            (M::Min, _) => format!("({x}).min({y})"),
            (M::Max, _) => format!("({x}).max({y})"),
            (M::Clamp, K::Float) => format!("({x}).max({y}).min({z})"),
            (M::Clamp, _) => format!("({x}).max({y}).min({z})"),
            (M::Saturate, _) => format!("({x}).clamp(0.0, 1.0)"),
            (M::Cos, _) => format!("({x}).cos()"),
            (M::Cosh, _) => format!("({x}).cosh()"),
            (M::Sin, _) => format!("({x}).sin()"),
            (M::Sinh, _) => format!("({x}).sinh()"),
            (M::Tan, _) => format!("({x}).tan()"),
            (M::Tanh, _) => format!("({x}).tanh()"),
            (M::Acos, _) => format!("({x}).acos()"),
            (M::Asin, _) => format!("({x}).asin()"),
            (M::Atan, _) => format!("({x}).atan()"),
            (M::Atan2, _) => format!("({x}).atan2({y})"),
            (M::Radians, _) => format!("({x}).to_radians()"),
            (M::Degrees, _) => format!("({x}).to_degrees()"),
            (M::Ceil, _) => format!("({x}).ceil()"),
            (M::Floor, _) => format!("({x}).floor()"),
            (M::Round, _) => format!("({x}).round_ties_even()"),
            (M::Fract, _) => format!("(({x}) - ({x}).floor())"),
            (M::Trunc, _) => format!("({x}).trunc()"),
            (M::Exp, _) => format!("({x}).exp()"),
            (M::Exp2, _) => format!("({x}).exp2()"),
            (M::Log, _) => format!("({x}).ln()"),
            (M::Log2, _) => format!("({x}).log2()"),
            (M::Pow, _) => format!("({x}).powf({y})"),
            (M::Sqrt, _) => format!("({x}).sqrt()"),
            (M::InverseSqrt, _) => format!("(1.0 / ({x}).sqrt())"),
            (M::Sign, K::Sint) => format!("({x}).signum()"),
            (M::Sign, _) => format!(
                "{{ let s: f32 = {x}; if s > 0.0 {{ 1.0 }} else if s < 0.0 {{ -1.0 }} else {{ 0.0 }} }}"
            ),
            (M::Fma, _) => format!("(({x}) * ({y}) + ({z}))"),
            (M::Mix, _) => format!("{{ let t = {z}; ({x}) * (1.0 - t) + ({y}) * t }}"),
            (M::Step, _) => format!("(if ({y}) >= ({x}) {{ 1.0 }} else {{ 0.0 }})"),
            (M::SmoothStep, _) => format!(
                "{{ let t = ((({z}) - ({x})) / (({y}) - ({x}))).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }}"
            ),
            (other, _) => return Err(format!("math {other:?}")),
        };
        Ok(if vector {
            format!("std::array::from_fn(|i| {code})")
        } else {
            code
        })
    }

    fn block(&mut self, block: &naga::Block, out: &mut Out) -> Result<String, String> {
        let mut code = String::new();
        for statement in block.iter() {
            match statement {
                S::Emit(range) => {
                    for h in range.clone() {
                        code += &self.emit(h, out)?;
                    }
                }
                S::Block(inner) => code += &self.block(inner, out)?,
                S::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let c = self.value(*condition, out)?;
                    let a = self.block(accept, out)?;
                    let r = self.block(reject, out)?;
                    let _ = write!(code, "if {c} {{\n{a}}} else {{\n{r}}}\n");
                }
                S::Switch { selector, cases } => {
                    self.labels += 1;
                    let label = format!("'s{}", self.labels);
                    let selector = self.value(*selector, out)?;
                    let _ = write!(
                        code,
                        "#[allow(unused_labels)]\n{label}: {{ match {selector} {{\n"
                    );
                    let mut patterns: Vec<String> = Vec::new();
                    let mut defaulted = false;
                    self.breaks.push(label.clone());
                    for case in cases {
                        patterns.push(match case.value {
                            naga::SwitchValue::I32(v) => v.to_string(),
                            naga::SwitchValue::U32(v) => v.to_string(),
                            naga::SwitchValue::Default => "_".into(),
                        });
                        if case.fall_through && case.body.is_empty() {
                            continue;
                        }
                        defaulted |= patterns.iter().any(|p| p == "_");
                        let pattern = if patterns.iter().any(|p| p == "_") {
                            "_".to_owned()
                        } else {
                            patterns.join(" | ")
                        };
                        let body = self.block(&case.body, out)?;
                        let _ = write!(code, "{pattern} => {{\n{body}}}\n");
                        patterns.clear();
                    }
                    self.breaks.pop();
                    if !defaulted {
                        code += "_ => {}\n";
                    }
                    code += "} }\n";
                }
                S::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    self.labels += 1;
                    let outer = format!("'l{}", self.labels);
                    let inner = format!("'c{}", self.labels);
                    self.breaks.push(outer.clone());
                    self.continues.push(inner.clone());
                    let body = self.block(body, out)?;
                    let after = self.block(continuing, out)?;
                    self.breaks.pop();
                    self.continues.pop();
                    let leave = match break_if {
                        Some(c) => format!("if {} {{ break {outer}; }}\n", self.value(*c, out)?),
                        None => String::new(),
                    };
                    // A bound on turns, so a shader bug cannot hang a frame.
                    let _ = write!(
                        code,
                        "{{ let mut turns = 0u32;\n#[allow(unused_labels)]\n{outer}: loop {{\n#[allow(unused_labels)]\n{inner}: {{\n{body}}}\n{after}{leave}turns += 1; if turns > 4096 {{ break {outer}; }}\n}} }}\n"
                    );
                }
                S::Break => {
                    let label = self.breaks.last().ok_or("a break outside")?;
                    let _ = write!(code, "break {label};\n");
                }
                S::Continue => {
                    let label = self.continues.last().ok_or("a continue outside")?;
                    let _ = write!(code, "break {label};\n");
                }
                S::Return { value } => match value {
                    Some(v) => {
                        let v = self.value(*v, out)?;
                        let _ = write!(code, "return {v};\n");
                    }
                    None => code += "return;\n",
                },
                S::Kill => code += "return Default::default();\n",
                S::Store { pointer, value } => {
                    let Place::Local(path) = self.place(*pointer, out)? else {
                        return Err("storing to a uniform".into());
                    };
                    let v = self.value(*value, out)?;
                    let _ = write!(code, "{path} = {v};\n");
                }
                S::Call {
                    function,
                    arguments,
                    result,
                } => {
                    let name = self.m.names[function].clone();
                    let mut args = vec!["ctx".to_owned()];
                    for a in arguments {
                        args.push(self.value(*a, out)?);
                    }
                    let call = format!("{name}({})", args.join(", "));
                    match result {
                        Some(r) => code += &self.assign(*r, call, out)?,
                        None => {
                            let _ = write!(code, "{call};\n");
                        }
                    }
                }
                other => return Err(format!("statement {other:?}")),
            }
        }
        Ok(code)
    }
}

enum Place {
    Local(String),
    Uniform {
        buffer: &'static str,
        offset: String,
        ty: Handle<naga::Type>,
    },
    UniformScalar {
        buffer: &'static str,
        offset: String,
        kind: K,
    },
}

fn scalar_at(buffer: &str, offset: &str, kind: K) -> String {
    match kind {
        K::Float | K::AbstractFloat => format!("f32::from_bits(word(ctx.{buffer}, {offset}))"),
        K::Sint | K::AbstractInt => format!("(word(ctx.{buffer}, {offset}) as i32)"),
        K::Uint => format!("word(ctx.{buffer}, {offset})"),
        K::Bool => format!("(word(ctx.{buffer}, {offset}) != 0)"),
    }
}

fn literal(l: naga::Literal) -> Result<String, String> {
    use naga::Literal as L;
    Ok(match l {
        L::F32(v) => format!("f32::from_bits({:#010x})", v.to_bits()),
        L::F64(v) => format!("f32::from_bits({:#010x})", (v as f32).to_bits()),
        L::AbstractFloat(v) => format!("f32::from_bits({:#010x})", (v as f32).to_bits()),
        L::I32(v) => format!("({v}i32)"),
        L::U32(v) => format!("{v}u32"),
        L::AbstractInt(v) => format!("({v}i32)"),
        L::Bool(v) => v.to_string(),
        other => return Err(format!("literal {other:?}")),
    })
}

fn kind_of(inner: &T) -> Result<K, String> {
    Ok(match inner {
        T::Scalar(s) | T::Vector { scalar: s, .. } | T::Matrix { scalar: s, .. } => s.kind,
        other => return Err(format!("the kind of {other:?}")),
    })
}

fn operator(op: Bin, kind: K, a: String, b: String) -> Result<String, String> {
    let integer = matches!(kind, K::Sint | K::Uint | K::AbstractInt);
    Ok(match op {
        Bin::Add if integer => format!("({a}).wrapping_add({b})"),
        Bin::Subtract if integer => format!("({a}).wrapping_sub({b})"),
        Bin::Multiply if integer => format!("({a}).wrapping_mul({b})"),
        Bin::Divide if integer => format!("({a}).checked_div({b}).unwrap_or({a})"),
        Bin::Modulo if integer => format!("({a}).checked_rem({b}).unwrap_or(0)"),
        Bin::Add => format!("(({a}) + ({b}))"),
        Bin::Subtract => format!("(({a}) - ({b}))"),
        Bin::Multiply => format!("(({a}) * ({b}))"),
        Bin::Divide => format!("(({a}) / ({b}))"),
        Bin::Modulo => format!("(({a}) % ({b}))"),
        Bin::Equal => format!("(({a}) == ({b}))"),
        Bin::NotEqual => format!("(({a}) != ({b}))"),
        Bin::Less => format!("(({a}) < ({b}))"),
        Bin::LessEqual => format!("(({a}) <= ({b}))"),
        Bin::Greater => format!("(({a}) > ({b}))"),
        Bin::GreaterEqual => format!("(({a}) >= ({b}))"),
        Bin::And => format!("(({a}) & ({b}))"),
        Bin::ExclusiveOr => format!("(({a}) ^ ({b}))"),
        Bin::InclusiveOr => format!("(({a}) | ({b}))"),
        Bin::LogicalAnd => format!("(({a}) && ({b}))"),
        Bin::LogicalOr => format!("(({a}) || ({b}))"),
        Bin::ShiftLeft => format!("({a}).wrapping_shl({b})"),
        Bin::ShiftRight => format!("({a}).wrapping_shr({b})"),
    })
}

fn cast(x: String, from: K, to: K, convert: bool) -> String {
    let target = scalar_type(to);
    if !convert {
        return match (from, to) {
            (K::Float, K::Uint) => format!("({x}).to_bits()"),
            (K::Float, K::Sint) => format!("(({x}).to_bits() as i32)"),
            (K::Uint, K::Float) => format!("f32::from_bits({x})"),
            (K::Sint, K::Float) => format!("f32::from_bits(({x}) as u32)"),
            _ => format!("(({x}) as {target})"),
        };
    }
    match (from, to) {
        (K::Bool, K::Float) => format!("(if {x} {{ 1.0 }} else {{ 0.0 }})"),
        (_, K::Bool) if from == K::Float => format!("(({x}) != 0.0)"),
        (_, K::Bool) => format!("(({x}) != 0)"),
        _ => format!("(({x}) as {target})"),
    }
}

/// The two 5x5 blurs, `soften` and `halation`, are worked out once for the
/// whole picture (see `blur.rs`): the call that does it, put ahead of the
/// shader's own loop, which is left for the pixels it declines. The helpers
/// it needs are translated by now, being declared before their callers.
fn blur_shortcut(m: &Module<'_>, f: &naga::Function) -> Option<String> {
    let name_of = |want: &str| {
        m.module
            .functions
            .iter()
            .find(|(_, g)| g.name.as_deref() == Some(want))
            .and_then(|(h, _)| m.names.get(&h))
            .cloned()
    };
    let (soften, arguments) = match f.name.as_deref()? {
        "soften" => (true, 2),
        "halation" => (false, 6),
        _ => return None,
    };
    if f.arguments.len() != arguments {
        return None;
    }
    let sample = name_of("sample_premultiplied")?;
    let texel = name_of("texel")?;
    Some(if soften {
        format!(
            "if let Some(sum) = super::blur::gather(ctx, {sample}, a0, std::array::from_fn(|i| {texel}(ctx)[i] * a1 * 0.5), None) {{\n    \
             return std::array::from_fn(|i| sum[i] / sum[3].max(1e-6));\n}}\n"
        )
    } else {
        let luma = name_of("luma")?;
        let screen = name_of("screen")?;
        format!(
            "if let Some(sum) = super::blur::gather(ctx, {sample}, a0, std::array::from_fn(|i| {texel}(ctx)[i] * a3 * 0.5), Some(({luma}, a2))) {{\n    \
             return {screen}(ctx, a1, std::array::from_fn(|i| (sum[i] / 25.0 * a4[i] * a5).max(0.0)));\n}}\n"
        )
    })
}

/// Translates one function and, first, everything it calls; returns the
/// name it was written under.
fn translate(
    m: &Module<'_>,
    f: &naga::Function,
    info: &naga::valid::FunctionInfo,
    out: &mut Out,
) -> Result<String, String> {
    let mut function = Function {
        m,
        f,
        info,
        declared: Vec::new(),
        breaks: Vec::new(),
        continues: Vec::new(),
        labels: 0,
    };
    let mut params = vec!["ctx: &Ctx<'_>".to_owned()];
    for (i, argument) in f.arguments.iter().enumerate() {
        let ty = m.type_name(&m.module.types[argument.ty].inner, out)?;
        params.push(format!("mut a{i}: {ty}"));
    }
    let result = match &f.result {
        Some(r) => format!(" -> {}", m.type_name(&m.module.types[r.ty].inner, out)?),
        None => String::new(),
    };
    let mut locals = String::new();
    for (h, local) in f.local_variables.iter() {
        let ty = m.type_name(&m.module.types[local.ty].inner, out)?;
        let init = match local.init {
            Some(e) => function.initial(e, out)?,
            None => "Default::default()".into(),
        };
        let _ = writeln!(locals, "    let mut l{}: {ty} = {init};", h.index());
    }
    let body = function.block(&f.body, out)?;
    let declared = function.declared.join("\n");
    let tail = if f.result.is_some() {
        "#[allow(unreachable_code)]\n{ Default::default() }\n"
    } else {
        ""
    };
    let shortcut = blur_shortcut(m, f).unwrap_or_default();
    let text = format!(
        "({}){result} {{\n{shortcut}{declared}\n{locals}{body}{tail}}}\n",
        params.join(", ")
    );
    let name = format!("f{:016x}", hash_of(&text));
    out.functions.insert(name.clone(), text);
    Ok(name)
}

/// One shader: its entry points translated, their names by entry.
fn shader(
    source: &str,
    entries: &[String],
    stage_pictures: Vec<String>,
    out: &mut Out,
) -> Result<Vec<String>, String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.to_string())?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| format!("{e:?}"))?;
    let mut m = Module {
        module: &module,
        info: &info,
        names: HashMap::new(),
        stage_pictures,
    };
    // Functions are declared before their callers in the arena.
    for (h, f) in module.functions.iter() {
        let name = translate(&m, f, &m.info[h], out);
        match name {
            Ok(name) => {
                m.names.insert(h, name);
            }
            // An unused library function the translator cannot do is no
            // harm; one that is used fails at its caller.
            Err(_) => {
                m.names.insert(h, "missing_function".into());
            }
        }
    }
    let mut names = Vec::new();
    for entry in entries {
        let (at, point) = module
            .entry_points
            .iter()
            .enumerate()
            .find(|(_, p)| &p.name == entry)
            .ok_or_else(|| format!("no entry {entry}"))?;
        let name = translate(&m, &point.function, info.get_entry_point(at), out)?;
        names.push(name);
    }
    Ok(names)
}

/// Where each member of the shader's `frame` uniform sits.
fn frame_layout(source: &str) -> Vec<(String, u32)> {
    let Ok(module) = naga::front::wgsl::parse_str(source) else {
        return Vec::new();
    };
    for (_, global) in module.global_variables.iter() {
        if global.name.as_deref() == Some("frame")
            && let T::Struct { members, .. } = &module.types[global.ty].inner
        {
            return members
                .iter()
                .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
                .collect();
        }
    }
    Vec::new()
}

/// Keeps only the functions reachable from `roots`.
fn reachable(out: &Out, roots: &[String]) -> Vec<String> {
    let mut seen = std::collections::BTreeSet::new();
    let mut waiting: Vec<String> = roots.to_vec();
    while let Some(name) = waiting.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        if let Some(text) = out.functions.get(&name) {
            let mut rest = text.as_str();
            while let Some(at) = rest.find('f') {
                rest = &rest[at..];
                if rest.len() >= 18
                    && rest.as_bytes()[17] == b'('
                    && rest[1..17].bytes().all(|b| b.is_ascii_hexdigit())
                {
                    waiting.push(rest[..17].to_owned());
                }
                rest = &rest[1..];
            }
            if text.contains("missing_function(") {
                panic!("{name} calls a function that was not translated:\n{text}");
            }
        }
    }
    seen.into_iter().collect()
}

#[test]
#[ignore = "writes gen.rs from the catalogue"]
fn translate_shaders() {
    let catalogue = Catalogue::builtin();
    let mut out = Out::default();
    let mut effects = String::new();
    let mut transitions = String::new();
    let mut roots = Vec::new();
    let mut failed = Vec::new();
    let ids: Vec<String> = catalogue
        .packages()
        .map(|p| p.manifest.effect.id.clone())
        .collect();
    for id in &ids {
        let layout = |source: &str| {
            let parts: Vec<String> = frame_layout(source)
                .iter()
                .map(|(n, o)| format!("(\"{n}\", {o})"))
                .collect();
            format!("&[{}]", parts.join(", "))
        };
        if let Some(pass) = catalogue
            .get(id)
            .and_then(|p| p.pass(&BTreeMap::new(), None))
        {
            let entries: Vec<String> = pass
                .stages
                .iter()
                .map(|s| s.entry.clone())
                .chain(std::iter::once("fs_main".to_owned()))
                .collect();
            let pictures: Vec<String> = pass
                .stages
                .iter()
                .map(|s| s.entry.trim_start_matches("fs_").to_owned())
                .collect();
            match shader(&pass.source, &entries, pictures, &mut out) {
                Ok(names) => {
                    roots.extend(names.iter().cloned());
                    let entries: Vec<String> = names
                        .iter()
                        .map(|n| format!("|ctx, uv| {n}(ctx, VS(uv))"))
                        .collect();
                    let _ = writeln!(
                        effects,
                        "    (\"{id}\", &[{}], {}),",
                        entries.join(", "),
                        layout(&pass.source)
                    );
                }
                Err(error) => failed.push(format!("{id}: {error}")),
            }
        } else if let Some(pass) = catalogue.transition_pass(id, &BTreeMap::new(), 0.5) {
            match shader(&pass.source, &["fs_main".to_owned()], Vec::new(), &mut out) {
                Ok(names) => {
                    roots.extend(names.iter().cloned());
                    let _ = writeln!(
                        transitions,
                        "    (\"{id}\", |ctx, uv| {}(ctx, VS(uv)), {}),",
                        names[0],
                        layout(&pass.source)
                    );
                }
                Err(error) => failed.push(format!("{id}: {error}")),
            }
        }
    }
    assert!(failed.is_empty(), "not translated:\n{}", failed.join("\n"));
    let used = reachable(&out, &roots);
    // The vertex output every entry takes: its shape by the struct's name.
    let mut file = String::from(
        "// Generated by generate.rs from the effect packages; do not edit.\n\
         use super::rt::{Ctx, word};\n\n\
         pub(super) type Entry = fn(&Ctx<'_>, [f32; 2]) -> [f32; 4];\n\
         pub(super) type Layout = &'static [(&'static str, u32)];\n\n",
    );
    let text: String = used
        .iter()
        .filter_map(|n| out.functions.get(n).map(|t| format!("fn {n}{t}\n")))
        .collect();
    for (name, body) in &out.structs {
        if text.contains(name.as_str()) {
            let _ = write!(
                file,
                "#[derive(Clone, Copy, Default)]\nstruct {name} {{\n{body}}}\n"
            );
        }
    }
    // `VsOut` is the struct whose fields are a vec4 and a vec2.
    let vs = out
        .structs
        .iter()
        .find(|(_, b)| b.as_str() == "    f0: [f32; 4],\n    f1: [f32; 2],\n")
        .map(|(n, _)| n.clone())
        .expect("the vertex output");
    let _ = write!(
        file,
        "#[allow(non_snake_case)]\nfn VS(uv: [f32; 2]) -> {vs} {{ {vs} {{ f0: [0.0; 4], f1: uv }} }}\n\n"
    );
    file += &text;
    let _ = write!(
        file,
        "pub(super) static EFFECTS: &[(&str, &[Entry], Layout)] = &[\n{effects}];\n\n"
    );
    let _ = write!(
        file,
        "pub(super) static TRANSITIONS: &[(&str, Entry, Layout)] = &[\n{transitions}];\n"
    );
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders/gen.rs");
    std::fs::write(path, file).expect("written");
    eprintln!("{} functions written", used.len());
}
