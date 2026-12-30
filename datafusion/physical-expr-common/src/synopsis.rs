// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Planning-time statistics estimates for the output of one expression.
//!
//! [`ExprSynopsis`] is the value that an expression-level statistics walk
//! propagates through an expression tree. It wraps the relation-level
//! [`ColumnStatistics`] and adds the field that `ColumnStatistics` has no
//! place for: the `selectivity` of a Boolean predicate.

use arrow::datatypes::{DataType, Schema};
use datafusion_common::extensions::Extensions;
use datafusion_common::stats::Precision;
use datafusion_common::{ColumnStatistics, ScalarValue, Statistics};

/// Statistics estimate for the output values of one expression.
///
/// A synopsis must never drive a correctness decision, such as pruning,
/// because it is an estimate and can be wrong.
#[derive(Debug, Clone)]
pub struct ExprSynopsis {
    /// Statistics of the output values.
    pub column: ColumnStatistics,
    /// For a Boolean predicate, the fraction of input rows for which it is
    /// true, in [0, 1].
    pub selectivity: Option<f64>,
    /// Type-erased custom statistics, for example a sketch.
    pub extensions: Extensions,
    /// Data type of the output values.
    pub data_type: DataType,
}

impl ExprSynopsis {
    /// A synopsis with no known information, for a value of the given type.
    pub fn unknown(data_type: DataType) -> Self {
        Self {
            column: ColumnStatistics::new_unknown(),
            selectivity: None,
            extensions: Extensions::new(),
            data_type,
        }
    }

    /// A synopsis that holds the given column statistics.
    pub fn from_column(column: ColumnStatistics, data_type: DataType) -> Self {
        Self {
            column,
            ..Self::unknown(data_type)
        }
    }

    /// The synopsis of a constant, which is both the minimum and the maximum.
    /// A literal produces one value per input row, so a non-NULL constant has
    /// one distinct value, or none on an empty input, and a NULL constant has
    /// no distinct value and `num_rows` NULLs. The sum is the value times
    /// `num_rows`, and the byte size is the width of a primitive type times
    /// `num_rows`. A NULL constant occupies no bytes.
    pub fn literal(value: ScalarValue, num_rows: Precision<usize>) -> Self {
        let data_type = value.data_type();
        let column = if value.is_null() {
            let null_count = match num_rows {
                Precision::Exact(n) => Precision::Exact(n),
                _ => Precision::Absent,
            };
            ColumnStatistics {
                null_count,
                max_value: Precision::Exact(value.clone()),
                min_value: Precision::Exact(value.clone()),
                sum_value: Precision::Exact(value),
                distinct_count: Precision::Exact(0),
                byte_size: Precision::Exact(0),
            }
        } else {
            let distinct_count = match num_rows {
                Precision::Exact(0) | Precision::Inexact(0) => num_rows,
                Precision::Exact(_) => Precision::Exact(1),
                Precision::Inexact(_) | Precision::Absent => Precision::Inexact(1),
            };
            let byte_size = data_type
                .primitive_width()
                .map_or(Precision::Absent, |width| {
                    num_rows.multiply(&Precision::Exact(width))
                });
            let widened_sum = Precision::Exact(value.clone()).cast_to_sum_type();
            let sum_value = widened_sum
                .get_value()
                .and_then(|sum| {
                    Precision::<ScalarValue>::from(num_rows)
                        .cast_to(&sum.data_type())
                        .ok()
                })
                .map(|row_count| widened_sum.multiply(&row_count))
                .unwrap_or(Precision::Absent);
            ColumnStatistics {
                null_count: Precision::Exact(0),
                max_value: Precision::Exact(value.clone()),
                min_value: Precision::Exact(value),
                sum_value,
                distinct_count,
                byte_size,
            }
        };
        Self {
            column,
            ..Self::unknown(data_type)
        }
    }

    /// The number of distinct values, if known.
    pub fn ndv(&self) -> Option<usize> {
        match self.column.distinct_count {
            Precision::Exact(n) | Precision::Inexact(n) => Some(n),
            Precision::Absent => None,
        }
    }

    /// Gets a reference to a custom statistics extension by type.
    pub fn get_extension<T: 'static + Send + Sync>(&self) -> Option<&T> {
        self.extensions.get::<T>()
    }

    /// Sets a custom statistics extension.
    pub fn set_extension<T: 'static + Send + Sync>(&mut self, value: T) {
        self.extensions.insert(value);
    }

    /// Checks whether an extension of the given type is present.
    pub fn has_extension<T: 'static + Send + Sync>(&self) -> bool {
        self.extensions.contains::<T>()
    }
}

/// Per-call input to [`PhysicalExpr::synopsis_from_inputs`]: the
/// relation-level statistics and the schema of the expression's input.
///
/// The fields are private so that a new call parameter can be added without
/// changing the trait method's signature.
///
/// [`PhysicalExpr::synopsis_from_inputs`]: crate::physical_expr::PhysicalExpr::synopsis_from_inputs
#[derive(Debug, Clone, Copy)]
pub struct SynopsisArgs<'a> {
    input_stats: &'a Statistics,
    input_schema: &'a Schema,
}

impl<'a> SynopsisArgs<'a> {
    /// Creates arguments for the given input statistics and schema.
    pub fn new(input_stats: &'a Statistics, input_schema: &'a Schema) -> Self {
        Self {
            input_stats,
            input_schema,
        }
    }

    /// The relation-level statistics of the expression's input.
    pub fn input_stats(&self) -> &'a Statistics {
        self.input_stats
    }

    /// The schema of the expression's input.
    pub fn input_schema(&self) -> &'a Schema {
        self.input_schema
    }
}
